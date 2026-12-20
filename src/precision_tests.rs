//! Precision suite for the `Product` exactness proof (`bound.rs`): a mechanized derivation of every
//! butterfly core's rounding constants, independent high-precision references, twiddle and kernel
//! conformance, whole-transform conformance, and adversarial end-to-end products at the proven
//! boundary.

use crate::bound::{
    candidate_within, core_constant, costs_for_mode, error_bound, error_k, find_product_plan_for, force_product_costs,
    has_product_size, max_checked_norm_product, max_norm_product, norm_product, norm_within, operand_bound,
    product_costs, product_plan, product_plan_with, CostPlanner, ProductCostTable, ProductCosts, AVX2_FMA_COST,
    AVX2_FMA_COSTS, AVX512_COST, AVX512_COSTS, CHECKED_NORM_LIMIT, COST_MARGIN_PCT, COST_TWOS, EXACT_NORM_LIMIT,
    NEON_FCMA_COST, NEON_FCMA_COSTS,
    NO_COSTS, transform_rhos, BETA, BETA_W, CMADD_ACC, CMADD_TERM, CSQR_GAMMA, GAMMA, MAX_CHECKED_SQUARE_LIMBS,
    MAX_SQUARE_LIMBS, MAX_VERIFIABLE_SQUARE_LIMBS, MU, MUL_SHIFT_ACC_TERM, MUL_SHIFT_FRESH, PLAIN_MUL_GEN_ACC,
    PLAIN_MUL_GEN_FRESH, PLAIN_SQR_GEN_ACC, PLAIN_SQR_GEN_FRESH, SHIFT_ACC_TERM, SHIFT_FRESH, SQR_SHIFT_ACC_TERM,
    SQR_SHIFT_FRESH, U_F64 as U,
};
use crate::bound::{SpectrumError, SpectrumErrorOf, Ub, CHAIN_DEPTH, CHAIN_FLOOR, CHAIN_SLACK, CHAIN_UNDERFLOWS};
use crate::dev::{fft_natural_order, fft_transform_order, product_raw, transform};
use crate::product::{digit_norm_sq, inject_fault, recombine};
use crate::simd::{backends, cadd, cap_lanes, csub, production_mode, is_exact_pow2, root_dd, sin_cos_dd_on, Complex, Dd, DdC, Lanes};
use crate::size::{
    fft_table_points, find_product_digits, next_part_size, product_digit_words, product_scratch_words, product_table_words,
    size_parts, FFT_ODD_PARTS, PRODUCT_DIGIT_LINE, PRODUCT_SCRATCH_LINE, PRODUCT_TABLE_LINE,
};
use crate::spectrum::{twist_factors_for_test, RunTwists};
use crate::tests::{boundary, conv_by, schoolbook, test_sizes};
use crate::transform::{
    bfly3_core, bfly4_core, bfly5_core, bfly7_core, core_2, core_2_unfused, frequency, pow2_zp_cutoff, transform_with_tables,
    turned_bits, fused_pairs, pairs_mode, pass9_apart, PairsMode, StageTables, COS_PI_8, R3_S1, R5_C2, R5_S1, R5_S2, R7_C1, R7_C2, R7_C3, R7_S1, R7_S2, R7_S3, ROOT16,
    ROOT4, ROOT8, SIN_PI_8, SQRT1_2,
};
use crate::twiddles::{exact_roots, stages, FftBackward, FftDir, FftForward, ProductLent, SliceFftTwiddles, Tables};
use crate::{FftError, Product, Shape, Sign, SpectrumPlan, Tuning, Verification};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::cell::RefCell;

const RELEASE: bool = !cfg!(debug_assertions);
// Upward slack for this file's own `f64` bound arithmetic.
const SLACK: f64 = 1.0 + 1.0 / (1u64 << 40) as f64;
const BETA_U: f64 = BETA as f64 / 65_536.0;

// Runs `f` under every backend this CPU runs: scalar, then NEON / `simd128`, or AVX2 unfused, AVX2+FMA
// and AVX-512F, with the uncapped (widest) one last as `cap == usize::MAX`.
fn each_backend(mut f: impl FnMut(usize, &'static str)) {
    for (cap, name) in backends() {
        cap_lanes(cap);
        f(cap, name);
    }
    cap_lanes(usize::MAX);
}

// -----------------------------------------------------------------------------
// Rigorous small-matrix spectral norms
// -----------------------------------------------------------------------------

// Upper bound on `||A||_2` via Collatz-Wielandt on `H = |fl(G)| + 2(k+2)u |A|^T |A|`.
fn spectral_upper(a: &[Vec<f64>]) -> f64 {
    let p = a.len();
    if p == 0 || a[0].is_empty() {
        return 0.0;
    }
    let q = a[0].len();
    let (n, k) = if q <= p { (q, p) } else { (p, q) };
    let at = |i: usize, j: usize| if q <= p { a[i][j] } else { a[j][i] };
    let mut h = vec![vec![0.0f64; n]; n];
    for (r, row) in h.iter_mut().enumerate() {
        for (c, slot) in row.iter_mut().enumerate() {
            let (mut g, mut abs) = (0.0f64, 0.0f64);
            for i in 0..k {
                g += at(i, r) * at(i, c);
                abs += (at(i, r) * at(i, c)).abs();
            }
            *slot = g.abs() + 2.0 * (k as f64 + 2.0) * U * abs;
        }
    }
    let mut v = vec![1.0f64; n];
    for _ in 0..500 {
        let w: Vec<f64> = h.iter().map(|row| row.iter().zip(&v).map(|(x, y)| x * y).sum()).collect();
        let top = w.iter().cloned().fold(0.0, f64::max);
        if top == 0.0 {
            return 0.0;
        }
        v = w.iter().map(|x| x / top).collect();
    }
    v.iter_mut().for_each(|x| *x = x.max(1e-30));
    let lambda = h
        .iter()
        .zip(&v)
        .map(|(row, &vi)| row.iter().zip(&v).map(|(x, y)| x * y).sum::<f64>() / vi)
        .fold(0.0f64, f64::max);
    lambda.sqrt() * SLACK
}

fn spectral_2x2(a: f64, b: f64, c: f64, d: f64) -> f64 {
    let s = a * a + b * b + c * c + d * d;
    let det = (a * d - b * c).abs();
    let disc = (s * s - 4.0 * det * det).max(0.0).sqrt();
    ((s + disc) / 2.0).sqrt() * SLACK * SLACK
}

// -----------------------------------------------------------------------------
// `Tracked`: symbolic `Lanes` deriving each butterfly core's `(eta, kappa)` from its code
// -----------------------------------------------------------------------------

const MAX_REAL_IN: usize = 14;
const MAX_SOURCES: usize = 160;

#[derive(Clone, Copy)]
struct Tracked {
    konst: Option<f64>,
    depth: u32,
    lin: [Dd; MAX_REAL_IN],
    err: [f64; MAX_SOURCES],
}

#[derive(Clone)]
struct Source {
    depth: u32,
    lin: [f64; MAX_REAL_IN],
    e2: f64,
    e1: f64,
    d2: f64,
    d1: f64,
}

thread_local! {
    static SOURCES: RefCell<Vec<Source>> = const { RefCell::new(Vec::new()) };
}

impl Tracked {
    const ZERO: Self = Tracked { konst: None, depth: 0, lin: [Dd::ZERO; MAX_REAL_IN], err: [0.0; MAX_SOURCES] };

    fn rounded(mut self) -> Self {
        let lin = self.lin.map(|d| d.hi + d.lo);
        let (e2, e1) = SOURCES.with(|s| {
            s.borrow()
                .iter()
                .enumerate()
                .fold((0.0, 0.0), |(a, b), (o, src)| (a + self.err[o].abs() * src.d2, b + self.err[o].abs() * src.d1))
        });
        let (e2, e1) = (e2 * SLACK, e1 * SLACK);
        let n2 = lin.iter().map(|c| c * c).sum::<f64>().sqrt();
        let ninf = lin.chunks(2).map(|p| p[0].hypot(p[1])).fold(0.0, f64::max);
        let src = Source { depth: self.depth, lin, e2, e1, d2: U * (n2 * SLACK + e2), d1: U * (ninf * SLACK + e1) };
        SOURCES.with(|s| {
            let mut s = s.borrow_mut();
            assert!(s.len() < MAX_SOURCES, "too many roundings");
            self.err[s.len()] = 1.0;
            s.push(src);
        });
        self
    }

    fn combine(self, rhs: Self, sign: f64) -> Self {
        assert!(self.konst.is_none() && rhs.konst.is_none(), "constants enter cores only as multipliers");
        let mut out = Tracked::ZERO;
        for i in 0..MAX_REAL_IN {
            out.lin[i] = if sign > 0.0 { self.lin[i].add(rhs.lin[i]) } else { self.lin[i].sub(rhs.lin[i]) };
        }
        for i in 0..MAX_SOURCES {
            out.err[i] = self.err[i] + sign * rhs.err[i];
        }
        out.depth = self.depth.max(rhs.depth) + 1;
        out.rounded()
    }
}

impl Lanes for Tracked {
    const N: usize = 1;
    fn splat(x: f64) -> Self { Tracked { konst: Some(x), ..Tracked::ZERO } }
    unsafe fn load(_: *const f64) -> Self { unreachable!() }
    unsafe fn store(self, _: *mut f64) { unreachable!() }
    unsafe fn load_complex(_: *const Complex) -> (Self, Self) { unreachable!() }
    unsafe fn store_complex(_: *mut Complex, _: Self, _: Self) { unreachable!() }
    unsafe fn load_complex_rev(_: *const Complex) -> (Self, Self) { unreachable!() }
    unsafe fn store_complex_rev(_: *mut Complex, _: Self, _: Self) { unreachable!() }
    fn vabs(self) -> Self { unreachable!() }
    fn vmax(self, _: Self) -> Self { unreachable!() }
    fn vround(self) -> Self { unreachable!() }
    fn vadd(self, rhs: Self) -> Self { self.combine(rhs, 1.0) }
    fn vsub(self, rhs: Self) -> Self { self.combine(rhs, -1.0) }
    fn vmul(self, rhs: Self) -> Self {
        let (x, c) = match (self.konst, rhs.konst) {
            (Some(c), None) => (rhs, c),
            (None, Some(c)) => (self, c),
            _ => panic!("cores multiply data only by constants"),
        };
        let mut out = Tracked::ZERO;
        let cd = Dd { hi: c, lo: 0.0 };
        for i in 0..MAX_REAL_IN {
            out.lin[i] = x.lin[i].mul_on::<f64>(cd);
        }
        for i in 0..MAX_SOURCES {
            out.err[i] = c * x.err[i];
        }
        if is_exact_pow2(c) {
            out.depth = x.depth;
            return out;
        }
        out.depth = x.depth + 1;
        out.rounded()
    }
    fn vneg(self) -> Self {
        match self.konst {
            Some(c) => Tracked::splat(-c),
            None => {
                let mut out = self;
                out.lin.iter_mut().for_each(|c| *c = c.neg());
                out.err.iter_mut().for_each(|c| *c = -*c);
                out
            }
        }
    }
}

type Tc = (Tracked, Tracked);

// Exact DFT a core computes, checked complex-linear and unitary (`F F^H = r I`).
fn core_dft(r: usize, outs: &[Tc]) -> Vec<Vec<DdC>> {
    let mut f = vec![vec![DdC::ONE; r]; r];
    for (j, (y, row)) in outs.iter().zip(f.iter_mut()).enumerate() {
        for (i, entry) in row.iter_mut().enumerate() {
            let (a, b) = (y.0.lin[2 * i].hi, y.0.lin[2 * i + 1].hi);
            let (c, d) = (y.1.lin[2 * i].hi, y.1.lin[2 * i + 1].hi);
            assert!((d - a).abs() < 1e-9 && (b + c).abs() < 1e-9, "output {j} is not complex-linear in input {i}");
            let turn = (-c).atan2(a) / core::f64::consts::TAU;
            let k = ((turn * r as f64).round() as i64).rem_euclid(r as i64) as usize;
            *entry = root_dd(k, r);
            assert!((entry.re.hi - a).abs() < 1e-9 && (entry.im.hi - c).abs() < 1e-9, "output {j} input {i}: not a root");
        }
    }
    for j in 0..r {
        for l in 0..r {
            let dot = (0..r).fold((0.0, 0.0), |(sr, si), i| {
                let (a, b, c, d) = (f[j][i].re.hi, f[j][i].im.hi, f[l][i].re.hi, -f[l][i].im.hi);
                (sr + a * c - b * d, si + a * d + b * c)
            });
            let want = if j == l { r as f64 } else { 0.0 };
            assert!((dot.0 - want).abs() < 1e-9 && dot.1.abs() < 1e-9, "rows {j}, {l} of the core are not a DFT's");
        }
    }
    f
}

// Derived `(eta, kappa)` in units of `u` against the exact DFT `F` its outputs compute.
fn core_constants(r: usize, outs: &[Tc]) -> (f64, f64) {
    assert_eq!(outs.len(), r);
    let n = 2 * r;
    let f = core_dft(r, outs);
    let mut delta = vec![vec![0.0f64; n]; n];
    for (j, y) in outs.iter().enumerate() {
        for i in 0..r {
            let (fr, fi) = (f[j][i].re, f[j][i].im);
            delta[2 * j][2 * i] = y.0.lin[2 * i].sub(fr).hi;
            delta[2 * j][2 * i + 1] = y.0.lin[2 * i + 1].add(fi).hi;
            delta[2 * j + 1][2 * i] = y.1.lin[2 * i].sub(fi).hi;
            delta[2 * j + 1][2 * i + 1] = y.1.lin[2 * i + 1].sub(fr).hi;
        }
    }
    let sources = SOURCES.with(|s| s.borrow().clone());
    let g = |o: usize| -> Vec<f64> { outs.iter().flat_map(|y| [y.0.err[o], y.1.err[o]]).collect() };

    let group_bound = |members: &[usize]| -> f64 {
        if members.is_empty() {
            return 0.0;
        }
        let gt: Vec<Vec<f64>> = members.iter().map(|&o| g(o)).collect();
        let rows: Vec<Vec<f64>> = members.iter().map(|&o| sources[o].lin[..n].to_vec()).collect();
        let e2 = members.iter().map(|&o| sources[o].e2 * sources[o].e2).sum::<f64>().sqrt();
        spectral_upper(&gt) * U * (spectral_upper(&rows) + e2 * SLACK) * SLACK
    };
    let max_depth = sources.iter().map(|s| s.depth).max().unwrap_or(0);
    let by_depth: f64 = (0..=max_depth)
        .map(|d| group_bound(&(0..sources.len()).filter(|&o| sources[o].depth == d).collect::<Vec<_>>()))
        .sum();
    let one_group = group_bound(&(0..sources.len()).collect::<Vec<_>>());
    let eta = (spectral_upper(&delta) + by_depth.min(one_group)) * SLACK / (r as f64).sqrt() / U * SLACK;

    let h = |o: usize, j: usize| (outs[j].0.err[o], outs[j].1.err[o]);
    let m = sources.len();
    let anti = |o: usize, p: usize| -> f64 {
        let lin: f64 = (0..r)
            .map(|i| {
                let (al, be) = ((sources[o].lin[2 * i], sources[p].lin[2 * i]), (sources[o].lin[2 * i + 1], sources[p].lin[2 * i + 1]));
                (al.0 - be.1).hypot(al.1 + be.0)
            })
            .sum();
        let out: f64 = (0..r).map(|j| (h(p, j).0 + h(o, j).1).hypot(h(p, j).1 - h(o, j).0)).sum();
        lin + out
    };
    let (mut partner, mut used) = (vec![None; m], vec![false; m]);
    for o in 0..m {
        if used[o] {
            continue;
        }
        if let Some((mm, p)) = (0..m).filter(|&p| p != o && !used[p]).map(|p| (anti(o, p), p)).min_by(|a, b| a.0.total_cmp(&b.0)) {
            if mm < 1e-6 {
                partner[o] = Some(p);
                used[o] = true;
                used[p] = true;
            }
        }
    }
    let mut kappa = 0.0f64;
    for j in 0..r {
        for i in 0..r {
            let mut bound = spectral_2x2(delta[2 * j][2 * i], delta[2 * j][2 * i + 1], delta[2 * j + 1][2 * i], delta[2 * j + 1][2 * i + 1]);
            for (o, s) in sources.iter().enumerate() {
                let coef = |src: &Source| src.lin[2 * i].hypot(src.lin[2 * i + 1]) * SLACK + src.e1;
                let ho = h(o, j);
                match partner[o] {
                    Some(p) => {
                        let sp = &sources[p];
                        let (al, be) = ((s.lin[2 * i], sp.lin[2 * i]), (s.lin[2 * i + 1], sp.lin[2 * i + 1]));
                        let lin_c = ((al.0 + be.1).hypot(al.1 - be.0) + (al.0 - be.1).hypot(al.1 + be.0)) / 2.0;
                        let pair = U * (lin_c * SLACK + s.e1.hypot(sp.e1) * SLACK);
                        let hp = h(p, j);
                        bound += ho.0.hypot(ho.1) * pair + (hp.0 + ho.1).hypot(hp.1 - ho.0) * U * coef(sp);
                    }
                    None if used[o] => {}
                    None => bound += ho.0.hypot(ho.1) * U * coef(s),
                }
            }
            kappa = kappa.max(bound * SLACK);
        }
    }
    (eta, kappa * SLACK / U)
}

fn apply_core<V: Lanes, D: FftDir>(r: usize, x: &[(V, V)]) -> Vec<(V, V)> {
    match r {
        2 => vec![cadd(x[0], x[1]), csub(x[0], x[1])],
        3 => {
            let (a, b, c) = bfly3_core::<V, D>(x[0], (cadd(x[1], x[2]), csub(x[1], x[2])));
            vec![a, b, c]
        }
        4 => {
            let (a, b, c, d) = bfly4_core::<V, D>((x[0], x[1], x[2], x[3]));
            vec![a, b, c, d]
        }
        5 => {
            let (a, b, c, d, e) = bfly5_core::<V, D>(x[0], (cadd(x[1], x[4]), cadd(x[2], x[3]), csub(x[1], x[4]), csub(x[2], x[3])));
            vec![a, b, c, d, e]
        }
        7 => {
            let u = (cadd(x[1], x[6]), cadd(x[2], x[5]), cadd(x[3], x[4]));
            let v = (csub(x[1], x[6]), csub(x[2], x[5]), csub(x[3], x[4]));
            let (a, b, c, d, e, f, g) = bfly7_core::<V, D>(x[0], (u, v));
            vec![a, b, c, d, e, f, g]
        }
        _ => unreachable!(),
    }
}

fn tracked_core<D: FftDir>(r: usize) -> Vec<Tc> {
    assert!(2 * r <= MAX_REAL_IN);
    SOURCES.with(|s| s.borrow_mut().clear());
    let inp: Vec<Tc> = (0..r)
        .map(|i| {
            let (mut re, mut im) = (Tracked::ZERO, Tracked::ZERO);
            re.lin[2 * i] = Dd::ONE;
            im.lin[2 * i + 1] = Dd::ONE;
            (re, im)
        })
        .collect();
    apply_core::<Tracked, D>(r, &inp)
}

fn derived_core_constants() -> [(usize, f64, f64, f64, f64); 5] {
    [2, 3, 4, 5, 7].map(|r| {
        let (ef, kf) = core_constants(r, &tracked_core::<FftForward>(r));
        let (eb, kb) = core_constants(r, &tracked_core::<FftBackward>(r));
        (r, ef, eb, kf, kb)
    })
}

#[test]
fn test_core_constants_cover_derivation() {
    for (r, ef, eb, kf, kb) in derived_core_constants() {
        println!("radix-{r} core: eta {ef:.9} / {eb:.9} u, kappa {kf:.9} / {kb:.9} u (forward / backward)");
        let (eta, kappa) = core_constant(r);
        assert!(ef.max(eb) <= eta, "radix-{r}: derived eta {} exceeds bound.rs's {eta}", ef.max(eb));
        assert!(kf.max(kb) <= kappa, "radix-{r}: derived kappa {} exceeds bound.rs's {kappa}", kf.max(kb));
        assert!(eta - ef.max(eb) < 1e-4 && kappa - kf.max(kb) < 1e-4, "radix-{r}: bound.rs's constants are loose");
    }
}

// -----------------------------------------------------------------------------
// Independent 124-bit fixed-point sin/cos reference (Machin's formula)
// -----------------------------------------------------------------------------

const FX_BITS: u32 = 124;
const FX_ONE: i128 = 1 << FX_BITS;
type Fx = i128;

const fn fx_atan_inv(x: i128) -> Fx {
    let (mut power, mut sum, mut k) = (FX_ONE / x, 0i128, 0i128);
    while power != 0 {
        let term = power / (2 * k + 1);
        sum += if k % 2 == 0 { term } else { -term };
        power /= x * x;
        k += 1;
    }
    sum
}

const FX_HALF_PI: Fx = 2 * (4 * fx_atan_inv(5) - fx_atan_inv(239));

fn fx_mul(a: Fx, b: Fx) -> Fx {
    const LO: u128 = u64::MAX as u128;
    let neg = (a < 0) != (b < 0);
    let (x, y) = (a.unsigned_abs(), b.unsigned_abs());
    let (x1, x0, y1, y0) = (x >> 64, x & LO, y >> 64, y & LO);
    let (p00, p01, p10, p11) = (x0 * y0, x0 * y1, x1 * y0, x1 * y1);
    let mid = (p00 >> 64) + (p01 & LO) + (p10 & LO);
    let lo = (p00 & LO) | ((mid & LO) << 64);
    let hi = p11 + (p01 >> 64) + (p10 >> 64) + (mid >> 64);
    let r = ((hi << (128 - FX_BITS)) | (lo >> FX_BITS)) as i128;
    if neg { -r } else { r }
}

// `(sin, cos)(2 pi k / n)` in 124-bit fixed point (error < 2^-112).
fn fx_sin_cos(k: usize, n: usize) -> (Fx, Fx) {
    let (k, n) = ((k % n) as u128, n as u128);
    let t = 4 * k;
    let (quadrant, rho) = (t / n, t % n);
    let (swap, r) = if 2 * rho > n { (true, n - rho) } else { (false, rho) };
    let hp = FX_HALF_PI as u128;
    let phi = ((hp / n) * r + (hp % n) * r / n) as i128;
    let sq = fx_mul(phi, phi);
    let (mut s, mut term, mut j) = (phi, phi, 1i128);
    while term != 0 {
        term = -fx_mul(term, sq) / ((2 * j) * (2 * j + 1));
        s += term;
        j += 1;
    }
    let (mut c, mut term, mut j) = (FX_ONE, FX_ONE, 1i128);
    while term != 0 {
        term = -fx_mul(term, sq) / ((2 * j - 1) * (2 * j));
        c += term;
        j += 1;
    }
    let (s, c) = if swap { (c, s) } else { (s, c) };
    match quadrant {
        0 => (s, c),
        1 => (c, -s),
        2 => (-s, -c),
        _ => (-c, s),
    }
}

fn fx_of(x: f64) -> Fx { (x * FX_ONE as f64) as i128 }
fn fx_to_f64(x: Fx) -> f64 { x as f64 / FX_ONE as f64 }

#[test]
fn test_fixed_point_reference_identities() {
    let near = |a: Fx, b: Fx| (a - b).abs() < 1 << 14;
    assert!((fx_to_f64(FX_HALF_PI) - core::f64::consts::FRAC_PI_2).abs() < 1e-15);
    let half = FX_ONE / 2;
    assert!(near(fx_sin_cos(1, 12).0, half), "sin(pi/6)");
    assert!(near(fx_sin_cos(1, 6).1, half), "cos(pi/3)");
    let (s, c) = fx_sin_cos(1, 8);
    assert!(near(s, c) && near(fx_mul(s, s), half), "pi/4");
    assert_eq!(fx_sin_cos(3, 12), (FX_ONE, 0), "pi/2");
    for n in [7usize, 25, 360, 1000, 65_536, 1 << 30] {
        for k in [1usize, 2, n / 3, n / 2 - 1, n - 1, 12_345 % n] {
            let (s, c) = fx_sin_cos(k, n);
            assert!(near(fx_mul(s, s) + fx_mul(c, c), FX_ONE), "pythagoras at {k}/{n}");
            if ((3 * k) as u128) < n as u128 * 4 {
                let want = 3 * s - 4 * fx_mul(fx_mul(s, s), s);
                assert!(near(fx_sin_cos(3 * k, n).0, want), "triple angle at {k}/{n}");
            }
        }
    }
}

// -----------------------------------------------------------------------------
// `sin_cos_dd` and twiddle tables against the fixed-point reference
// -----------------------------------------------------------------------------

#[test]
fn test_sin_cos_dd_is_within_2_pow_minus_100() {
    let mut worst = 0.0f64;
    let mut check = |k: usize, n: usize| {
        let (s, c) = sin_cos_dd_on::<f64>(k, n);
        let (rs, rc) = fx_sin_cos(k, n);
        let e = fx_to_f64((fx_of(s.hi) + fx_of(s.lo) - rs).abs()).max(fx_to_f64((fx_of(c.hi) + fx_of(c.lo) - rc).abs()));
        worst = worst.max(e);
        assert!(e <= 2f64.powi(-100), "sin_cos_dd({k}, {n}) is off by 2^{:.1}", e.log2());
    };
    for n in 1..=if RELEASE { 1 << 11 } else { 1 << 7 } {
        for k in 0..n {
            check(k, n);
        }
    }
    let mut rng = StdRng::seed_from_u64(7);
    for _ in 0..if RELEASE { 2000 } else { 100 } {
        let n = rng.gen_range(2..(1u64 << 44).min(usize::MAX as u64) as usize);
        for k in [0, 1, n / 8, n / 4 + 1, n - 1, rng.gen_range(0..n), rng.gen_range(0..n)] {
            check(k, n);
        }
    }
    println!("sin_cos_dd worst error: 2^{:.2}", worst.log2());
}

fn fx_roots(n: usize) -> Vec<(Fx, Fx)> {
    (0..n).map(|e| { let (s, c) = fx_sin_cos(e, n); (c, -s) }).collect()
}

fn root_error(w: Complex, (re, im): (Fx, Fx)) -> f64 {
    fx_to_f64(fx_of(w.re) - re).hypot(fx_to_f64(fx_of(w.im) - im)) / U
}

#[test]
fn test_every_twiddle_is_within_beta() {
    let mut worst = 0.0f64;
    let mut check_one = |n: usize, with_recombine: bool| {
        let roots = fx_roots(n);
        let at = |e: usize, order: usize| roots[(e % order) * (n / order)];
        let mut see = |w: Complex, want: (Fx, Fx), what: &str| {
            let e = root_error(w, want);
            assert!(e <= BETA_U, "{what} at n={n}: error {e} u");
            worst = worst.max(e);
        };
        let mut check_complex = |tw: &SliceFftTwiddles<'_>| {
            let (outer, core) = stages(n);
            for &(radix, len, leg) in outer.iter().filter(|s| s.0 != 0) {
                let tbl = tw.stage(radix, len);
                for k in 1..radix {
                    for j in 0..leg {
                        see(tbl[(k - 1) * leg + j], at(k * j, len), "outer stage");
                    }
                }
            }
            for (j, &w) in tw.top_rad2().iter().enumerate() {
                see(w, at(j, core), "top radix-2");
            }
            let ce = tw.core_even();
            let mut q = 4;
            while q - 4 + 3 * q <= ce.len() {
                for j in 0..q {
                    see(ce[q - 4 + j], at(j, 4 * q), "core w1");
                    see(ce[q - 4 + q + j], at(2 * j, 4 * q), "core w2");
                    see(ce[q - 4 + 2 * q + j], at(3 * j, 4 * q), "core w3");
                }
                q *= 4;
            }
        };
        if with_recombine {
            let mut words = vec![0u64; product_table_words(2 * n).unwrap()];
            let lent = ProductLent::build(2 * n, &mut words);
            check_complex(&lent.complex);
            let bits = n.trailing_zeros();
            let core = 1usize << bits;
            let rec = lent.recombine;
            if n == core {
                see(rec[0], at(0, core), "recombine");
                let mut h = 1;
                while h < core / 2 {
                    for i in 0..h {
                        see(rec[h + i], at(turned_bits(2 * h + i, bits), core), "recombine");
                    }
                    h *= 2;
                }
            } else {
                for (r, &w) in rec.iter().enumerate() {
                    see(w, at(turned_bits(r, bits), core), "recombine");
                }
            }
        } else {
            let mut buf = vec![Complex::ZERO; fft_table_points(n)];
            check_complex(&SliceFftTwiddles::build(n, &mut buf));
        }
    };
    for n in test_sizes(if RELEASE { 1 << 16 } else { 1 << 10 }, 1) {
        check_one(n, true);
    }
    if RELEASE {
        for n in [1 << 18, 45 << 13, 27 << 14, 7 << 16] {
            check_one(n, false);
        }
    }
    println!("worst table twiddle: {worst:.6} u (beta = {BETA_U:.6} u)");
}

#[test]
fn test_tables_are_bit_identical_across_backends() {
    let build = |digits: usize| {
        let need = product_table_words(digits).unwrap();
        let mut words = vec![0u64; need + 8];
        let at = boundary(&words);
        ProductLent::build(digits, &mut words[at..at + need]);
        words[at..at + need].to_vec()
    };
    for n in test_sizes(if RELEASE { 1 << 15 } else { 1 << 9 }, 1) {
        cap_lanes(1);
        let scalar = build(2 * n);
        for (cap, name) in backends() {
            cap_lanes(cap);
            assert!(build(2 * n) == scalar, "tables differ from scalar at n={n} on {name}");
        }
    }
    cap_lanes(usize::MAX);
}

#[test]
fn test_literal_constants_are_correctly_rounded() {
    let cases: [(f64, Fx, &str); 14] = [
        (R3_S1, fx_sin_cos(1, 3).0, "R3_S1"),
        (R5_C2, (fx_sin_cos(1, 5).1 - fx_sin_cos(2, 5).1) / 2, "R5_C2"),
        (R5_S1, fx_sin_cos(1, 5).0, "R5_S1"),
        (R5_S2, fx_sin_cos(2, 5).0, "R5_S2"),
        (R7_C1, fx_sin_cos(1, 7).1, "R7_C1"),
        (R7_C2, fx_sin_cos(2, 7).1, "R7_C2"),
        (R7_C3, fx_sin_cos(3, 7).1, "R7_C3"),
        (R7_S1, fx_sin_cos(1, 7).0, "R7_S1"),
        (R7_S2, fx_sin_cos(2, 7).0, "R7_S2"),
        (R7_S3, fx_sin_cos(3, 7).0, "R7_S3"),
        (SQRT1_2, fx_sin_cos(1, 8).1, "SQRT1_2"),
        (COS_PI_8, fx_sin_cos(1, 16).1, "COS_PI_8"),
        (SIN_PI_8, fx_sin_cos(1, 16).0, "SIN_PI_8"),
        (0.5, fx_sin_cos(1, 12).0, "1/2"),
    ];
    for (c, want, name) in cases {
        let half_ulp = 2f64.powi(c.abs().log2().floor() as i32 - 53);
        let err = fx_to_f64((fx_of(c) - want).abs());
        assert!(err <= half_ulp, "{name} = {c} is {err} from its value (half an ulp is {half_ulp})");
    }
    for (roots, n) in [(&ROOT4[..], 4), (&ROOT8[..], 8), (&ROOT16[..], 16)] {
        let want = fx_roots(n);
        for (j, &w) in roots.iter().enumerate() {
            assert!(root_error(w, want[j]) <= BETA_U, "w_{n}^{j}");
        }
    }
}

// -----------------------------------------------------------------------------
// Double-double references
// -----------------------------------------------------------------------------

const DDC_ZERO: DdC = DdC { re: Dd::ZERO, im: Dd::ZERO };

fn ddc(z: Complex) -> DdC { DdC { re: Dd { hi: z.re, lo: 0.0 }, im: Dd { hi: z.im, lo: 0.0 } } }
fn dc_add(a: DdC, b: DdC) -> DdC { DdC { re: a.re.add(b.re), im: a.im.add(b.im) } }
fn dc_sub(a: DdC, b: DdC) -> DdC { DdC { re: a.re.sub(b.re), im: a.im.sub(b.im) } }
fn dc_conj(a: DdC) -> DdC { DdC { re: a.re, im: a.im.neg() } }
fn dc_dist(w: Complex, exact: DdC) -> f64 {
    exact.re.sub(Dd { hi: w.re, lo: 0.0 }).hi.hypot(exact.im.sub(Dd { hi: w.im, lo: 0.0 }).hi)
}

fn dd_dft(x: &[DdC], inv: bool) -> Vec<DdC> {
    let n = x.len();
    let roots: Vec<DdC> = (0..n).map(|e| { let w = root_dd(e, n); if inv { dc_conj(w) } else { w } }).collect();
    fn rec(x: &[DdC], start: usize, stride: usize, n: usize, roots: &[DdC], rs: usize) -> Vec<DdC> {
        if n == 1 {
            return vec![x[start]];
        }
        let p = [2, 3, 5, 7].into_iter().find(|&p| n.is_multiple_of(p)).unwrap_or(n);
        let m = n / p;
        let subs: Vec<Vec<DdC>> = (0..p).map(|r| rec(x, start + r * stride, stride * p, m, roots, rs * p)).collect();
        let total = roots.len();
        let mut out = vec![DDC_ZERO; n];
        for (k, slot) in out.iter_mut().enumerate() {
            let mut acc = subs[0][k % m];
            for (r, sub) in subs.iter().enumerate().skip(1) {
                acc = dc_add(acc, sub[k % m].mul(roots[(r * k * rs) % total]));
            }
            *slot = acc;
        }
        out
    }
    rec(x, 0, 1, n, &roots, 1)
}

#[test]
fn test_dd_dft_matches_naive() {
    let mut rng = StdRng::seed_from_u64(11);
    for n in [1usize, 2, 3, 4, 6, 8, 12, 15, 20, 28, 45, 64, 90] {
        let x: Vec<DdC> = (0..n).map(|_| ddc(Complex::new(rng.gen_range(-1.0..1.0), rng.gen_range(-1.0..1.0)))).collect();
        for inv in [false, true] {
            for (k, &got) in dd_dft(&x, inv).iter().enumerate() {
                let mut want = DDC_ZERO;
                for (j, &xj) in x.iter().enumerate() {
                    let w = root_dd(j * k % n, n);
                    want = dc_add(want, xj.mul(if inv { dc_conj(w) } else { w }));
                }
                let e = dc_sub(got, want);
                let err = e.re.hi.hypot(e.im.hi);
                assert!(err < 1e-28 * n as f64, "dd DFT of {n} at {k}: {err}");
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Kernel tightness, whole transforms, and recombination
// -----------------------------------------------------------------------------

#[test]
fn test_cores_stay_within_their_constants() {
    cap_lanes(usize::MAX);
    let mut rng = StdRng::seed_from_u64(13);
    for (r, ef, eb, kf, kb) in derived_core_constants() {
        for inv in [false, true] {
            let f = core_dft(r, &if inv { tracked_core::<FftBackward>(r) } else { tracked_core::<FftForward>(r) });
            let (eta, kappa) = if inv { (eb, kb) } else { (ef, kf) };
            let measure = |x: &[Complex]| -> (f64, f64) {
                let lanes: Vec<(f64, f64)> = x.iter().map(|z| (z.re, z.im)).collect();
                let y = if inv { apply_core::<f64, FftBackward>(r, &lanes) } else { apply_core::<f64, FftForward>(r, &lanes) };
                let (mut e2, mut einf) = (0.0f64, 0.0f64);
                for (j, &(yr, yi)) in y.iter().enumerate() {
                    let want = x.iter().enumerate().fold(DDC_ZERO, |acc, (i, &xi)| dc_add(acc, ddc(xi).mul(f[j][i])));
                    let d = dc_dist(Complex::new(yr, yi), want);
                    e2 += d * d;
                    einf = einf.max(d);
                }
                let n2 = x.iter().map(|z| z.re * z.re + z.im * z.im).sum::<f64>().sqrt();
                let n1: f64 = x.iter().map(|z| z.re.hypot(z.im)).sum();
                (e2.sqrt() / (U * (r as f64).sqrt() * n2), einf / (U * n1))
            };
            let (mut worst_e, mut worst_k) = (0.0f64, 0.0f64);
            for trial in 0..if RELEASE { 4000 } else { 300 } {
                let mut x: Vec<Complex> = (0..r)
                    .map(|_| match trial % 3 {
                        0 => Complex::new(rng.gen_range(-1.0..1.0), rng.gen_range(-1.0..1.0)),
                        1 => Complex::new(rng.gen_range(-32768i32..32768) as f64, rng.gen_range(-32768i32..32768) as f64),
                        _ => {
                            let t: f64 = rng.gen_range(0.0..core::f64::consts::TAU);
                            Complex::new(t.cos(), t.sin())
                        }
                    })
                    .collect();
                let (mut best, _) = measure(&x);
                for _ in 0..30 {
                    let mut y = x.clone();
                    let i = rng.gen_range(0..r);
                    y[i] = Complex::new(y[i].re * (1.0 + rng.gen_range(-1e-3..1e-3)), y[i].im + rng.gen_range(-1e-3..1e-3));
                    let (e, _) = measure(&y);
                    if e > best {
                        best = e;
                        x = y;
                    }
                }
                let (e, k) = measure(&x);
                worst_e = worst_e.max(e);
                worst_k = worst_k.max(k);
            }
            println!(
                "radix-{r} {}: observed eta {worst_e:.3} of {eta:.3} u, kappa {worst_k:.3} of {kappa:.3} u",
                if inv { "backward" } else { "forward" }
            );
            assert!(worst_e <= eta && worst_k <= kappa, "radix-{r} core exceeds its derived constants");
        }
    }
}

#[test]
fn test_transforms_stay_within_their_bounds() {
    let mut rng = StdRng::seed_from_u64(17);
    let (mut worst_f, mut worst_f_inf, mut worst_b) = (0.0f64, 0.0f64, 0.0f64);
    for n in test_sizes(if RELEASE { 1 << 13 } else { 1 << 7 }, 0) {
        let (rho_f, rho_b) = transform_rhos(n);
        let mut buf = vec![Complex::ZERO; fft_table_points(n)];
        let tw = SliceFftTwiddles::build(n, &mut buf);
        let a = 32_768.0;
        let mut inputs: Vec<Vec<Complex>> = vec![
            (0..n).map(|_| { let t: f64 = rng.gen_range(0.0..core::f64::consts::TAU); Complex::new(a * t.cos(), a * t.sin()) }).collect(),
            (0..n).map(|_| Complex::new(rng.gen_range(-32768i32..32768) as f64, rng.gen_range(-32768i32..32768) as f64)).collect(),
            (0..n).map(|j| { let s = if (4 * j / n.max(4)).is_multiple_of(2) { a } else { -a }; Complex::new(s, -s) }).collect(),
        ];
        let odd = n >> n.trailing_zeros();
        for f in [0, n / 2, n / 4 + 1, n / odd.max(3) + 1, rng.gen_range(0..n)] {
            inputs.push((0..n).map(|j| { let w = root_dd(f * j % n, n).round(); Complex::new(a * w.re, -a * w.im) }).collect());
        }
        for x in inputs {
            let xd: Vec<DdC> = x.iter().map(|&z| ddc(z)).collect();
            let (fwd, bwd) = (dd_dft(&xd, false), dd_dft(&xd, true));
            let n2 = x.iter().map(|z| z.re * z.re + z.im * z.im).sum::<f64>().sqrt();
            let n1: f64 = x.iter().map(|z| z.re.hypot(z.im)).sum();
            each_backend(|cap, _| {
                for leaf in [4, 30] {
                    let t = Tuning::default().with_leaf_log(leaf);
                    let mut y = x.clone();
                    transform::<FftForward>(&mut y, &tw, &t);
                    fft_natural_order(&mut y, &t);
                    let e2 = y.iter().zip(&fwd).map(|(&g, &w)| dc_dist(g, w).powi(2)).sum::<f64>().sqrt();
                    let ef_inf = y.iter().zip(&fwd).map(|(&g, &w)| dc_dist(g, w)).fold(0.0, f64::max);
                    let rf = if n == 1 { assert_eq!(e2, 0.0); 0.0 } else { e2 / (rho_f * (n as f64).sqrt() * n2) };
                    let rfi = if n == 1 { assert_eq!(ef_inf, 0.0); 0.0 } else { ef_inf / (rho_b * n1) };
                    let mut z = x.clone();
                    fft_transform_order(&mut z, &t);
                    transform::<FftBackward>(&mut z, &tw, &t);
                    let einf = z.iter().zip(&bwd).map(|(&g, &w)| dc_dist(g, w)).fold(0.0, f64::max);
                    let rb = if n == 1 { assert_eq!(einf, 0.0); 0.0 } else { einf / (rho_b * n1) };
                    assert!(rf <= 1.0 && rfi <= 1.0 && rb <= 1.0, "n={n}, {cap} lanes, leaf_log {leaf}: {rf}, {rfi}, {rb}");
                    worst_f = worst_f.max(rf);
                    worst_f_inf = worst_f_inf.max(rfi);
                    worst_b = worst_b.max(rb);
                }
            });
        }
    }
    println!("transforms: worst forward2 {worst_f:.4}, forward_inf {worst_f_inf:.4}, backward {worst_b:.4} of their bounds");
}

#[test]
fn test_zero_padded_forward_is_bit_identical() {
    let mut rng = StdRng::seed_from_u64(19);
    for n in test_sizes(if RELEASE { 1 << 13 } else { 1 << 8 }, 0) {
        if n <= 1 {
            continue;
        }
        let mut buf = vec![Complex::ZERO; fft_table_points(n)];
        let tw = SliceFftTwiddles::build(n, &mut buf);
        let cutoff = if n.is_power_of_two() { pow2_zp_cutoff(n) } else { StageTables::of(n, &tw).zp_cutoff() };
        if cutoff == 0 {
            continue;
        }
        let mut x = vec![Complex::ZERO; n];
        for z in &mut x[..cutoff] {
            *z = Complex::new(rng.gen_range(-32768i32..32768) as f64, rng.gen_range(-32768i32..32768) as f64);
        }
        each_backend(|cap, _| {
            let t = Tuning::default();
            let run = |zp: bool| {
                let mut y = x.clone();
                if n.is_power_of_two() {
                    core_2::<FftForward>(&mut y, tw.top_rad2(), tw.core_even(), &t, zp);
                } else {
                    transform_with_tables::<FftForward>(&mut y, &StageTables::of(n, &tw), &t, zp);
                }
                y.iter().map(|z| (z.re.to_bits(), z.im.to_bits())).collect::<Vec<_>>()
            };
            assert!(run(true) == run(false), "zero-padded forward differs at n={n} with {cap} lanes");
        });
    }
}

// The fused radix-9 pass (`pass_9`, odd parts 9, 27 and 45) is the two radix-3 passes it replaces,
// bit for bit on finite values (all it compares; an AVX2 NaN's payload may differ): forward (plain
// and zero-padded, with NaN past the cutoff so a read of the padding shows) and backward, on every backend (NEON's and AVX2+FMA's `pass_9_fast` included), with the
// pairs as tuned and with every pair the backend can fuse (`PairsMode::Always`: any inner leg, any
// table placement), over cores narrower than a vector (which run unfused) to inner legs past
// `PASS9_MAX_H`. Odd part 25 (unfused) checks the stage sequencing around the pairs.
#[test]
fn test_fused_outer_pairs_are_bit_identical() {
    let mut rng = StdRng::seed_from_u64(23);
    let sizes: Vec<usize> = test_sizes(if RELEASE { 1 << 19 } else { 1 << 12 }, 0)
        .into_iter()
        .filter(|&n| [9, 25, 27, 45].contains(&(n >> n.trailing_zeros())))
        .collect();
    assert!(sizes.len() >= 16);
    for n in sizes {
        let mut buf = vec![Complex::ZERO; fft_table_points(n)];
        let tw = SliceFftTwiddles::build(n, &mut buf);
        let tables = StageTables::of(n, &tw);
        let cutoff = tables.zp_cutoff();
        let x: Vec<Complex> = (0..n)
            .map(|_| Complex::new(rng.gen_range(-32768i32..32768) as f64, rng.gen_range(-32768i32..32768) as f64))
            .collect();
        let mut padded = x.clone();
        padded[cutoff..].fill(Complex::new(f64::NAN, f64::NAN));
        let bits = |y: &[Complex]| y.iter().map(|z| (z.re.to_bits(), z.im.to_bits())).collect::<Vec<_>>();
        each_backend(|cap, _| {
            for leaf in [4, 30] {
                let t = Tuning::default().with_leaf_log(leaf);
                let run = |mode: PairsMode| {
                    pairs_mode(mode);
                    let (mut f, mut z, mut b) = (x.clone(), padded.clone(), x.clone());
                    transform_with_tables::<FftForward>(&mut f, &tables, &t, false);
                    transform_with_tables::<FftForward>(&mut z, &tables, &t, true);
                    transform_with_tables::<FftBackward>(&mut b, &tables, &t, false);
                    pairs_mode(PairsMode::Tuned);
                    assert!(z.iter().all(|v| v.re.is_finite() && v.im.is_finite()), "{mode:?} read the padding at n={n}");
                    (bits(&f), bits(&z), bits(&b))
                };
                let apart = run(PairsMode::Apart);
                for mode in [PairsMode::Tuned, PairsMode::Always] {
                    let fused = run(mode);
                    let at = format!("at n={n} with {cap} lanes, leaf_log {leaf}, {mode:?}");
                    assert!(fused.0 == apart.0, "fused forward differs {at}");
                    assert!(fused.1 == apart.1, "fused zero-padded forward differs {at}");
                    assert!(fused.2 == apart.2, "fused backward differs {at}");
                }
            }
        });
    }
}

// PERF2-M1: the fused radix-8 top pass (`top_pass_8`, AVX2+FMA's interleaved `top_pass_8_fast`)
// is bit-identical to the radix-2 top layer and halves' top radix-4 passes it replaces, on every
// backend, forward (zero-padded too) and backward. `leaf_log` 30 puts every odd-log2 core's halves
// within `TOP_RADIX8_REACH` (halves as leaves); 6 and the preset fuse over depth-first halves near
// the leaves and leave the rest unfused. At 32 points only NEON fuses (it takes the halves' `q = 4`
// radix-4 layer from `leaf_16_fast`, another audited op graph with compile-time roots); AVX2 keeps
// the unfused path there (`TOP_RADIX8_MIN_Q`), so every other backend is held bit for bit at 32 too.
#[test]
fn test_top_pass_8_matches_unfused_passes() {
    let mut rng = StdRng::seed_from_u64(23);
    let tunings = [Tuning::default().with_leaf_log(30), Tuning::default().with_leaf_log(6), Tuning::default()];
    let bits = |y: &[Complex]| y.iter().map(|z| (z.re.to_bits(), z.im.to_bits())).collect::<Vec<_>>();
    for log in (5..=if RELEASE { 15 } else { 11 }).step_by(2) {
        let n = 1usize << log;
        let mut buf = vec![Complex::ZERO; fft_table_points(n)];
        let tw = SliceFftTwiddles::build(n, &mut buf);
        let x: Vec<Complex> = (0..n).map(|_| Complex::new(rng.gen_range(-1.0..1.0), rng.gen_range(-1.0..1.0))).collect();
        let mut x_zp = x.clone();
        x_zp[n / 2..].fill(Complex::ZERO);
        each_backend(|_, name| {
            if n == 32 && name == "NEON" {
                return;
            }
            for t in &tunings {
                for (input, zp) in [(&x, false), (&x_zp, true)] {
                    let (mut fused, mut unfused) = (input.clone(), input.clone());
                    core_2::<FftForward>(&mut fused, tw.top_rad2(), tw.core_even(), t, zp);
                    core_2_unfused::<FftForward>(&mut unfused, tw.top_rad2(), tw.core_even(), t, zp);
                    assert!(bits(&fused) == bits(&unfused), "forward (zp {zp}) n={n} on {name}, {t:?}");
                }
                let (mut fused, mut unfused) = (x.clone(), x.clone());
                core_2::<FftBackward>(&mut fused, tw.top_rad2(), tw.core_even(), t, false);
                core_2_unfused::<FftBackward>(&mut unfused, tw.top_rad2(), tw.core_even(), t, false);
                assert!(bits(&fused) == bits(&unfused), "backward n={n} on {name}, {t:?}");
            }
        });
    }
}

// Which outer stages fuse (`fused_pairs`): only on backends with `PASS9_MAX_H > 0`, for inner legs
// from `PASS9_MIN_H` to `PASS9_MAX_H`; up to `PASS9_FREE_H` wherever the tables lie; past it only
// with both twiddle tables at least `PASS9_GAP` from the data modulo `PASS9_SET_SPAN` (2 KiB of
// 16 KiB on AArch64, as on the M1 a table sharing the data's L1 sets made the fused sweep 6-58%
// slower than two passes, lent tables and data both page-aligned; 512 B of 4 KiB on AVX2+FMA).
#[test]
fn test_fused_pairs_keep_tables_apart() {
    fn at<V: Lanes>(d: usize) -> bool {
        pass9_apart::<V>(core::ptr::null(), core::ptr::null::<u8>().wrapping_add(d).cast())
    }
    for d in [0, 64, 128, 1024, 2047, 14_337, 16_320, 16_384, 32_768 + 1000] {
        assert!(!at::<f64>(d), "a table {d} bytes past the data shares its sets");
    }
    for d in [2048, 4096, 8192, 12_288, 14_336, 16_384 + 2048] {
        assert!(at::<f64>(d), "a table {d} bytes past the data is apart from it");
    }
    // (`black_box`: the limits are 0 off AArch64.)
    let fusing = std::hint::black_box(<f64 as Lanes>::PASS9_MAX_H) != 0;
    assert_eq!(fusing, cfg!(target_arch = "aarch64"), "only AArch64's scalar fallback fuses");
    // (n, inner leg h): 4608 = 9 * 512 (below PASS9_MIN_H with `fcma`), 9216 = 9 * 1024 (at it),
    // 18,432 = 9 * 2048, 9 * 2^15 past PASS9_MAX_H.
    check_pairs::<f64>(&[(4608, 512), (9216, 1024), (18_432, 2048), (9 << 15, 1 << 15)]);
    #[cfg(target_arch = "x86_64")]
    {
        use crate::simd::Avx2;
        for d in [0, 64, 511, 3585, 4032, 4096, 8192 + 100, 12_288] {
            assert!(!at::<Avx2>(d), "AVX2: a table {d} bytes past the data shares its sets");
        }
        for d in [512, 1984, 2048, 3584, 4096 + 1024, 16_384 + 3000] {
            assert!(at::<Avx2>(d), "AVX2: a table {d} bytes past the data is apart from it");
        }
        let (min_h, max_h) = (<Avx2 as Lanes>::PASS9_MIN_H, <Avx2 as Lanes>::PASS9_MAX_H);
        // (Off, `AVX2_PASS9` empties the range; `PairsMode::Always` still fuses.)
        assert!(max_h > 0 && (max_h >= min_h) == std::hint::black_box(crate::simd::AVX2_PASS9));
        // 2304 = 9 * 256 and 3456 = 27 * 128 (h = 384) below PASS9_MIN_H; 4608 = 9 * 512 at it;
        // 18,432 (4097 limbs) and 27,648 = 27 * 2^10 (h = 3072, 6401 limbs); 36,864 = 9 * 2^12 at
        // PASS9_MAX_H; 9 * 2^13 past it; 45 * 2^10 (the pair is stages 1 and 2, five blocks).
        check_pairs::<Avx2>(&[
            (2304, 256),
            (3456, 384),
            (4608, 512),
            (18_432, 2048),
            (27_648, 3072),
            (36_864, 4096),
            (9 << 13, 1 << 13),
            (45 << 10, 1 << 10),
        ]);
        use crate::simd::Avx512;
        for d in [0, 64, 511, 3585, 4032, 4096, 8192 + 100, 12_288] {
            assert!(!at::<Avx512>(d), "AVX-512: a table {d} bytes past the data shares its sets");
        }
        for d in [512, 1984, 2048, 3584, 4096 + 1024, 16_384 + 3000] {
            assert!(at::<Avx512>(d), "AVX-512: a table {d} bytes past the data is apart from it");
        }
        let (min_h, max_h) = (<Avx512 as Lanes>::PASS9_MIN_H, <Avx512 as Lanes>::PASS9_MAX_H);
        assert!(max_h > 0 && (max_h >= min_h) == std::hint::black_box(crate::simd::AVX512_PASS9));
        check_pairs::<Avx512>(&[
            (2304, 256),
            (3456, 384),
            (4608, 512),
            (18_432, 2048),
            (27_648, 3072),
            (36_864, 4096),
            (9 << 13, 1 << 13),
            (45 << 10, 1 << 10),
        ]);
    }
}

// `fused_pairs::<V>` for each `(n, h)` (`h` the inner leg of the one fusable pair), over data at
// 256 placements 64 bytes apart below the outer table of that pair.
fn check_pairs<V: Lanes>(cases: &[(usize, usize)]) {
    let (min_h, max_h, free_h) = (V::PASS9_MIN_H, V::PASS9_MAX_H, V::PASS9_FREE_H);
    let fusing = std::hint::black_box(max_h) != 0;
    for &(n, h) in cases {
        let mut buf = vec![Complex::ZERO; fft_table_points(n)];
        let tw = SliceFftTwiddles::build(n, &mut buf);
        let tables = StageTables::of(n, &tw);
        let s = usize::from(n >> n.trailing_zeros() == 45);
        let (out, inner) = (tables.outer_table(s), tables.outer_table(s + 1));
        let (mut seen_apart, mut seen_close) = (false, false);
        for k in 0..256 {
            // Data `k * 64` bytes below the outer table.
            let x = out.cast::<u8>().wrapping_sub(k * 64).cast::<Complex>();
            let apart = pass9_apart::<V>(x, out) && pass9_apart::<V>(x, inner);
            (seen_apart, seen_close) = (seen_apart || apart, seen_close || !apart);
            let want = fusing && (min_h..=max_h).contains(&h) && (h <= free_h || apart);
            let fuse = fused_pairs::<V>(&tables, x);
            let at = format!("n={n}, data {} bytes below the outer table", k * 64);
            assert_eq!(fuse[s], want, "{at}");
            assert!(fuse.iter().enumerate().all(|(i, &f)| i == s || !f), "{at}");
            pairs_mode(PairsMode::Always);
            assert_eq!(fused_pairs::<V>(&tables, x)[s], fusing);
            pairs_mode(PairsMode::Apart);
            assert!(!fused_pairs::<V>(&tables, x)[s]);
            pairs_mode(PairsMode::Tuned);
        }
        assert!(seen_apart && seen_close);
    }
}

#[test]
fn test_mu_covers_its_derivation() {
    let (r2, r5, bw) = (2f64.sqrt(), 5f64.sqrt(), BETA_W as f64 / 65_536.0);
    let mul = spectral_2x2(2.0 * r2 + 5.0, 2.0 * r2 + 5.0, 4.0 * r2 + 2.0, 6.0 * r2 + 2.0 + bw) / 2.0;
    let (a, b, d) = (r5 + 5.0, 3.0 * r2 + 2.0, r5 + 4.0 * r2 + 2.0 + bw);
    let sqr = (a + d + ((a - d).powi(2) + 4.0 * b * b).sqrt()) / 4.0;
    let need = mul.max(sqr).max(r2) * (1.0 + 1e-9);
    assert!(MU as f64 / 65_536.0 >= need, "MU {} below its derivation {need}", MU as f64 / 65_536.0);
    assert!((MU as f64 / 65_536.0) < need + 1e-4, "MU is loose");
}

#[test]
fn test_recombination_stays_within_mu() {
    let mu = MU as f64 / 65_536.0 * U;
    let t = Tuning::default();
    let mut rng = StdRng::seed_from_u64(23);
    let mut worst = 0.0f64;
    for m in test_sizes(if RELEASE { 1 << 14 } else { 1 << 8 }, 1) {
        let mut words = vec![0u64; product_table_words(2 * m).unwrap()];
        let lent = ProductLent::build(2 * m, &mut words);
        let roots = exact_roots(&lent.complex, m);
        let spectrum = |rng: &mut StdRng, kind: usize| -> Vec<Complex> {
            (0..m)
                .map(|k| match kind {
                    0 => Complex::new(rng.gen_range(-1.0..1.0), rng.gen_range(-1.0..1.0)),
                    1 => { let a: f64 = rng.gen_range(0.0..core::f64::consts::TAU); Complex::new(a.cos(), a.sin()) }
                    _ => if k % 97 < 2 { Complex::new(rng.gen_range(-1.0..1.0), rng.gen_range(-1.0..1.0)) } else { Complex::ZERO },
                })
                .collect()
        };
        for kind in 0..3 {
            let (za, zb) = (spectrum(&mut rng, kind), spectrum(&mut rng, kind));
            for sqr in [false, true] {
                let zb = if sqr { za.clone() } else { zb.clone() };
                let mut nat_a: Vec<DdC> = za.iter().map(|&z| ddc(z)).collect();
                let mut nat_b: Vec<DdC> = zb.iter().map(|&z| ddc(z)).collect();
                fft_natural_order(&mut nat_a, &t);
                fft_natural_order(&mut nat_b, &t);
                let mut want: Vec<DdC> = (0..m)
                    .map(|k| {
                        let mk = (m - k) % m;
                        let (ea, da) = (dc_add(nat_a[k], dc_conj(nat_a[mk])), dc_sub(nat_a[k], dc_conj(nat_a[mk])));
                        let (eb, db) = (dc_add(nat_b[k], dc_conj(nat_b[mk])), dc_sub(nat_b[k], dc_conj(nat_b[mk])));
                        let oa = DdC { re: da.im, im: da.re.neg() };
                        let ob = DdC { re: db.im, im: db.re.neg() };
                        let ec = dc_add(ea.mul(eb), oa.mul(ob).mul(root_dd(k, m)));
                        let oc = dc_add(ea.mul(ob), oa.mul(eb));
                        dc_add(ec, DdC { re: oc.im.neg(), im: oc.re })
                    })
                    .collect();
                fft_transform_order(&mut want, &t);
                let norm = |z: &[Complex]| z.iter().map(|c| c.re * c.re + c.im * c.im).sum::<f64>().sqrt();
                let allowed = 8.0 * mu * norm(&za) * norm(&zb);
                each_backend(|_, on| {
                    let mut got = za.clone();
                    if sqr {
                        recombine::<true>(&mut got, &[], lent.recombine, &roots);
                    } else {
                        recombine::<false>(&mut got, &zb, lent.recombine, &roots);
                    }
                    let ratio = got.iter().zip(&want).map(|(&g, &w)| dc_dist(g, w)).sum::<f64>() / allowed;
                    assert!(ratio <= 1.0, "recombination at m={m} (sqr {sqr}, {on}): {ratio} of 8 mu |Za| |Zb|");
                    worst = worst.max(ratio);
                });
            }
        }
    }
    println!("recombination: worst {worst:.4} of 8 mu |Za| |Zb|");
}

// -----------------------------------------------------------------------------
// End to end: adversarial products at the proven boundary
// -----------------------------------------------------------------------------

fn limbs_from_digits(d: &[i32]) -> Vec<u64> {
    assert!(d.len().is_multiple_of(4) && *d.last().unwrap() > 0);
    let mut carry = 0i128;
    let out: Vec<u64> = d
        .chunks(4)
        .map(|c| {
            let v = c.iter().rev().fold(0i128, |acc, &x| acc * 65_536 + x as i128) + carry;
            carry = v >> 64;
            v as u64
        })
        .collect();
    assert_eq!(carry, 0, "digits of a negative number");
    out
}

const MAX: i32 = 32_767;

fn check_mod_m61(a: &[u64], b: &[u64], out: &[u64], what: &str) {
    const P: u128 = (1 << 61) - 1;
    let rem = |x: &[u64]| x.iter().rev().fold(0u128, |acc, &limb| (acc * ((1u128 << 64) % P) + limb as u128 % P) % P);
    assert_eq!(rem(out), rem(a) * rem(b) % P, "{what}: wrong product");
}

fn probe_product(plan: &Product<'_>, da: &[i32], db: Option<&[i32]>, full_check: bool, what: &str) -> f64 {
    let a = limbs_from_digits(da);
    let b = db.map(limbs_from_digits);
    let nb = b.as_ref().map_or(a.len(), |b| b.len());
    let mut scratch = vec![0u64; plan.scratch_len()];
    let mut out = vec![0u64; a.len() + nb];
    let (top, err) = product_raw(plan, &a, b.as_deref(), &mut out, &mut scratch);
    assert_eq!(top, 0);
    let bb = b.as_deref().unwrap_or(&a);
    if full_check {
        assert!(out == schoolbook(&a, bb), "{what}: wrong product");
    } else {
        check_mod_m61(&a, bb, &out, what);
    }
    let norm = |d: &[i32]| d.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
    let bound = error_bound(plan.digits() / 2, norm(da) * norm(db.unwrap_or(da)) * (1.0 + 1e-12));
    let ratio = err / bound;
    assert!(ratio <= 1.0, "{what}: error {err} exceeds the bound {bound}");
    ratio
}

// Least digit count whose guaranteed (`!checked`) or checked (`checked`) range holds `(len_a, len_b)`.
fn find_product_digits_within(len_a: usize, len_b: usize, checked: bool) -> Option<usize> {
    let limbs = len_a.checked_add(len_b)?;
    let p = norm_product(len_a, len_b);
    let table_cap = PRODUCT_TABLE_LINE.0 as u128 * limbs as u128 + PRODUCT_TABLE_LINE.1 as u128;
    let scratch_cap = PRODUCT_DIGIT_LINE.0 as u128 * limbs as u128 + PRODUCT_DIGIT_LINE.1 as u128;
    FFT_ODD_PARTS
        .iter()
        .filter_map(|&odd| next_part_size(limbs, odd)?.0.checked_mul(4))
        .filter(|&d| {
            let cap = if checked { max_checked_norm_product(d) } else { max_norm_product(d) };
            p <= cap
                && product_table_words(d).is_some_and(|w| w as u128 <= table_cap)
                && product_digit_words(d).is_some_and(|s| s as u128 <= scratch_cap)
        })
        .min()
}

// Whether the table `Product` plans on in this thread (`product_costs`: the backend's, or a test's
// `force_product_costs`) moves any plan (`bound.rs`, "Product plan cost"): elsewhere every plan is
// the least size.
fn cost_target() -> bool {
    product_costs().moves()
}

// The least size of `(len_a, len_b)`'s tier: the plan `Product` makes without cost moves.
fn least_plan(len_a: usize, len_b: usize) -> Option<(usize, u128)> {
    product_plan_with(len_a, len_b, &NO_COSTS)
}

// The plan `Product` makes for `(len_a, len_b)`, re-derived from the rule: the least size of the
// pair's tier, or where `product_costs` knows it, the cheapest size within the lines of the same
// tier (guaranteed -> guaranteed; checked -> `K` no larger; verifiable -> `candidate_within`) that
// costs under `100 - COST_MARGIN_PCT` percent of it.
fn expected_plan(len_a: usize, len_b: usize) -> Option<(usize, u128)> {
    let least = least_plan(len_a, len_b)?;
    let (limbs, p) = (len_a + len_b, norm_product(len_a, len_b));
    let cost = |d: usize| {
        let (part, twos) = size_parts(d / 4).unwrap();
        product_costs().cost(part, twos as u32)
    };
    let k_sq = |d: usize| (error_k(d / 2) as u128).pow(2);
    let guaranteed = p <= max_norm_product(least.0);
    let checked = !guaranteed && p <= max_checked_norm_product(least.0);
    let table_cap = PRODUCT_TABLE_LINE.0 as u128 * limbs as u128 + PRODUCT_TABLE_LINE.1 as u128;
    let scratch_cap = PRODUCT_DIGIT_LINE.0 as u128 * limbs as u128 + PRODUCT_DIGIT_LINE.1 as u128;
    let fastest = FFT_ODD_PARTS
        .iter()
        .filter_map(|&odd| next_part_size(limbs, odd)?.0.checked_mul(4))
        .filter(|&d| {
            product_table_words(d).is_some_and(|w| w as u128 <= table_cap)
                && product_digit_words(d).is_some_and(|s| s as u128 <= scratch_cap)
        })
        .filter(|&d| {
            if guaranteed {
                p <= max_norm_product(d)
            } else if checked {
                k_sq(d) <= least.1
            } else {
                candidate_within(len_a, len_b, k_sq(d))
            }
        })
        .filter(|&d| cost(d) > 0 && cost(least.0) > 0 && 100 * cost(d) < (100 - COST_MARGIN_PCT) * cost(least.0))
        .min_by_key(|&d| (cost(d), d));
    Some(fastest.map_or(least, |d| (d, k_sq(d))))
}

fn max_lb(ok: impl Fn(usize) -> bool) -> usize {
    let mut lb = 1;
    while ok(2 * lb) {
        lb *= 2;
    }
    let mut step = lb;
    while step > 1 {
        step /= 2;
        if ok(lb + step) {
            lb += step;
        }
    }
    lb
}

#[test]
fn test_adversarial_products_at_the_boundary() {
    let t = Tuning::default();
    let mut rng = StdRng::seed_from_u64(29);
    let (mut worst, mut worst_at) = (0.0f64, String::new());
    let mut record = |ratio: f64, what: String| {
        if ratio > worst {
            worst = ratio;
            worst_at = what;
        }
    };
    let families = |l: usize, m: usize, rng: &mut StdRng| -> Vec<(String, Vec<i32>)> {
        let (n, dn) = (4 * l, 2 * m);
        let sign = |b: bool| if b { MAX } else { -MAX - 1 };
        let mut fams: Vec<(String, Vec<i32>)> = vec![
            ("max".into(), vec![MAX; n]),
            ("min".into(), vec![-MAX - 1; n]),
            ("alternating".into(), (0..n).map(|i| sign(i % 2 == 0)).collect()),
            ("period 4".into(), (0..n).map(|i| sign(i % 4 < 2)).collect()),
            ("random signs".into(), (0..n).map(|_| sign(rng.gen())).collect()),
            ("uniform".into(), (0..n).map(|_| rng.gen_range(-MAX - 1..=MAX)).collect()),
        ];
        let odd = m >> m.trailing_zeros();
        for f in [dn / 4, dn / 8 + 1, dn / (2 * odd.max(3)), dn / 2 - 1, 1, rng.gen_range(1..dn / 2)] {
            fams.push((format!("square wave {f}/{dn}"), (0..n).map(|i| sign(root_dd(f * i % dn, dn).re.hi >= 0.0)).collect()));
        }
        for (_, d) in &mut fams {
            d[n - 1] = MAX;
        }
        let mut lifted: Vec<i32> = (0..n).map(|_| sign(rng.gen())).collect();
        lifted[n - 1] = 65_535;
        fams.push(("lifted top".into(), lifted));
        fams
    };
    let squares: &[usize] = if RELEASE { &[4096, 3072, 2560, 3584, 2304, 3823, 2688, 3200, 3456, 2880] } else { &[48, 100] };
    let lopsided: Vec<(usize, usize)> = if RELEASE {
        [64, 512, 2048].iter().map(|&la| (la, max_lb(|lb| find_product_digits_within(la, lb, false).is_some()))).collect()
    } else {
        vec![(5, 90)]
    };
    for &l in squares {
        let plan = Product::new(l, l, &t).unwrap();
        let m = plan.digits() / 2;
        for (name, d) in families(l, m, &mut rng) {
            let mut rev: Vec<i32> = d.iter().rev().cloned().collect();
            *rev.last_mut().unwrap() = MAX;
            each_backend(|cap, on| {
                let full = cap == usize::MAX && name == "random signs";
                let w1 = format!("{l}^2 {name} ({on})");
                record(probe_product(&plan, &d, None, full, &w1), w1);
                let w2 = format!("{l} x {l} {name} times itself ({on})");
                record(probe_product(&plan, &d, Some(&d), false, &w2), w2);
                let w3 = format!("{l} x {l} {name} times its reverse ({on})");
                record(probe_product(&plan, &d, Some(&rev), false, &w3), w3);
            });
        }
    }
    for &(la, lb) in &lopsided {
        let plan = Product::new(la, lb, &t).unwrap();
        let m = plan.digits() / 2;
        let (fa, fb) = (families(la, m, &mut rng), families(lb, m, &mut rng));
        for ((na, da), (_, db)) in fa.iter().zip(&fb) {
            each_backend(|_, on| {
                let what = format!("{la} x {lb} {na} ({on})");
                record(probe_product(&plan, da, Some(db), false, &what), what);
            });
        }
    }
    println!("products: worst {worst:.4} of the bound ({worst_at})");
}

// PERF2-M2: a cached plan's chunked lopsided products (`product_chunked`) with extreme balanced
// digits at the guarantee's boundary. The boundary products above go through `product_raw`, which
// never chunks; here each forced chunk is the longest its least size guarantees with the short
// operand (`K^2 (4 short + 3)(4 c + 3)` within a few percent under `2^76`), over three and a half
// chunks, and the operands are all `2^15 - 1`, all `-2^15`, alternating and random-sign digits, so
// every chunk's coefficients peak near the bound. Both operand orders, every backend, held to the
// schoolbook product; the model's own picks (`ChunkMode::Model`, chunked only where the table
// `Product` plans on has its chunk model on) and `2048 x 16,384` in 4096-limb chunks on the same
// digits.
#[test]
fn test_chunked_products_at_the_boundary() {
    use crate::product::{chunk_mode, ChunkMode, CHUNKED_RUNS};
    let t = Tuning::default();
    let mut rng = StdRng::seed_from_u64(37);
    let sign = |b: bool| if b { MAX } else { -MAX - 1 };
    let families = |l: usize, rng: &mut StdRng| -> Vec<Vec<i32>> {
        let n = 4 * l;
        let mut fams: Vec<Vec<i32>> = vec![
            vec![MAX; n],
            vec![-MAX - 1; n],
            (0..n).map(|i| sign(i % 2 == 0)).collect(),
            (0..n).map(|_| sign(rng.gen())).collect(),
        ];
        for d in &mut fams {
            d[n - 1] = MAX;
        }
        fams
    };
    // The longest chunk of a `short`-limb product that the least size holding it guarantees: how
    // `ChunkMode::Limbs` picks its size.
    let boundary_chunk = |short: usize| {
        let holds = |c: usize| {
            find_product_plan_for(short + c, norm_product(short, c))
                .is_some_and(|(_, k_sq)| norm_within(norm_product(short, c), k_sq, EXACT_NORM_LIMIT))
        };
        let c = max_lb(holds);
        let (_, k_sq) = find_product_plan_for(short + c, norm_product(short, c)).unwrap();
        assert!(holds(c) && !holds(c + 1), "{short}: {c} is not the guarantee's boundary");
        assert!(norm_product(short, c) * k_sq >= EXACT_NORM_LIMIT / 8 * 7, "{short}: {c} not near the bound");
        c
    };
    let mut cases: Vec<(usize, usize, ChunkMode)> = if RELEASE {
        let at = |s: usize, c: usize| (s, 3 * c + c / 2 + 1, ChunkMode::Limbs(c));
        [256, 2048, 6000].iter().map(|&s| at(s, boundary_chunk(s))).collect()
    } else {
        vec![(5, 141, ChunkMode::Limbs(40)), (64, 1051, ChunkMode::Limbs(300))]
    };
    if RELEASE {
        cases.push((2048, 16_384, ChunkMode::Limbs(4096)));
        cases.extend([(100, 10_000), (256, 16_384), (1000, 15_000)].map(|(s, l)| (s, l, ChunkMode::Model)));
    } else {
        cases.push((20, 400, ChunkMode::Model));
    }
    for (short, long, mode) in cases {
        let p = Product::new(short, long, &t).unwrap();
        let (fs, fl) = (families(short, &mut rng), families(long, &mut rng));
        let mut pairs: Vec<(&Vec<i32>, &Vec<i32>)> = fs.iter().zip(&fl).collect();
        pairs.push((&fs[0], &fl[1]));
        for (k, (ds, dl)) in pairs.into_iter().enumerate() {
            let (x, y) = (limbs_from_digits(ds), limbs_from_digits(dl));
            let want = schoolbook(&x, &y);
            for (a, b) in [(&x, &y), (&y, &x)] {
                each_backend(|_, on| {
                    let (mut out, mut scratch) = (vec![0u64; short + long], vec![0u64; p.scratch_len()]);
                    let before = CHUNKED_RUNS.with(|r| r.get());
                    chunk_mode(mode);
                    let r = p.mul(a, b, &mut out, &mut scratch);
                    chunk_mode(ChunkMode::Model);
                    let chunked = CHUNKED_RUNS.with(|r| r.get()) > before;
                    let what = format!("{short} x {long} family {k} under {mode:?} ({on}, {} first)", a.len());
                    let expect_chunked = mode != ChunkMode::Model || (product_costs().chunked() && short + long >= 128);
                    assert_eq!(chunked, expect_chunked, "{what}: chunked");
                    assert_eq!(r, Ok(0), "{what}");
                    assert!(out == want, "{what}: wrong product");
                });
            }
        }
    }
}

#[test]
fn test_hill_climbed_products_stay_within_the_bound() {
    let l = if RELEASE { 1024 } else { 32 };
    let plan = Product::new(l, l, &Tuning::default()).unwrap();
    let mut rng = StdRng::seed_from_u64(31);
    let mut d: Vec<i32> = (0..4 * l).map(|_| if rng.gen() { MAX } else { -MAX - 1 }).collect();
    d[4 * l - 1] = MAX;
    let mut scratch = vec![0u64; plan.scratch_len()];
    let mut out = vec![0u64; 2 * l];
    let err_of = |d: &[i32], out: &mut [u64], scratch: &mut [u64]| product_raw(&plan, &limbs_from_digits(d), None, out, scratch).1;
    let mut best = err_of(&d, &mut out, &mut scratch);
    for _ in 0..if RELEASE { 400 } else { 40 } {
        let mut e = d.clone();
        let (at, len) = (rng.gen_range(0..4 * l - 1), rng.gen_range(1..64));
        for x in e.iter_mut().skip(at).take(len.min(4 * l - 1 - at)) {
            *x = if *x == MAX { -MAX - 1 } else { MAX };
        }
        let err = err_of(&e, &mut out, &mut scratch);
        if err > best {
            best = err;
            d = e;
        }
    }
    let ratio = probe_product(&plan, &d, None, true, "hill-climbed square");
    println!("hill-climbed {l}^2: error {best:.4}, {ratio:.4} of the bound");
}

// -----------------------------------------------------------------------------
// The plan boundary & checked range
// -----------------------------------------------------------------------------

#[test]
fn test_plans_stop_at_the_proven_boundary() {
    let t = Tuning::default();
    assert!(find_product_digits_within(MAX_SQUARE_LIMBS, MAX_SQUARE_LIMBS, false).is_some());
    let max = MAX_CHECKED_SQUARE_LIMBS;
    let max_v = MAX_VERIFIABLE_SQUARE_LIMBS;
    for l in MAX_SQUARE_LIMBS + 1..=if RELEASE { max } else { MAX_SQUARE_LIMBS + 64 } {
        assert_eq!(find_product_digits_within(l, l, false), None, "square of {l} guaranteed");
        assert_eq!(least_plan(l, l).map(|p| p.0), find_product_digits_within(l, l, true), "square of {l}");
        assert_eq!(Some(Product::new(l, l, &t).unwrap().digits()), expected_plan(l, l).map(|p| p.0), "square of {l}");
    }
    assert!(Product::new(max, max, &t).is_ok());
    let mut tables = vec![0u64; Product::table_len(max, max, &t).unwrap()];
    assert!(Product::new_in(max, max, &mut tables, &t).is_ok());
    // Squares past `MAX_CHECKED_SQUARE_LIMBS` through `MAX_VERIFIABLE_SQUARE_LIMBS` now plan in
    // the verifiable tier instead of refusing with `Imprecise`.
    for l in [max + 1, 16_384, 32_768, 65_536, 131_072, max_v] {
        assert!(Product::is_verifiable(l, l), "square of {l}");
        assert_eq!(Some(Product::new(l, l, &t).unwrap().digits()), expected_plan(l, l).map(|p| p.0), "square of {l}");
    }
    // Past `MAX_VERIFIABLE_SQUARE_LIMBS` (262,143), squares exceed the `2^50` arithmetic ceiling.
    for l in max_v + 1..=if RELEASE { max_v + 1024 } else { max_v + 64 } {
        let want = Err(FftError::Imprecise { len_a: l, len_b: l });
        assert_eq!(Product::new(l, l, &t).map(|_| ()), want, "square of {l}");
        assert_eq!(Product::table_len(l, l, &t).map(|_| ()), want, "table_len of {l}");
        assert_eq!(Product::new_in(l, l, &mut tables, &t).map(|_| ()), want, "new_in of {l}");
    }
    let plan = Product::new(max, max, &t).unwrap();
    assert_eq!(plan.digits(), 131_072);
    // `131_072 / 4 = 32_768` limbs fit; squares through `16_384` fit and stay within `2^50`.
    assert!(plan.takes(max, max) && plan.takes(1, 32_767) && plan.takes(16_384, 16_384) && !plan.takes(16_385, 16_385));
    // The least size guaranteeing a square of 3823 limbs is 30,720 digits (`15 * 2^9` limbs), of
    // 3824 limbs 32,768; the plan may take a faster size of the tier (`cost_target()`).
    assert_eq!(least_plan(3823, 3823).map(|p| p.0), Some(30_720));
    assert!(norm_product(3823, 3823) <= max_norm_product(30_720) && norm_product(3824, 3824) > max_norm_product(30_720));
    assert_eq!(least_plan(3824, 3824).map(|p| p.0), Some(32_768));
    for n in [3823, 3824] {
        let plan = Product::new(n, n, &t).unwrap();
        assert!(Some(plan.digits()) == expected_plan(n, n).map(|p| p.0) && plan.guarantees(n, n));
        assert!(cost_target() || plan.digits() == least_plan(n, n).unwrap().0, "{n}");
        // It takes every pair its transform holds up to a square's norm, and no longer pair.
        let half = plan.digits() / 8;
        assert!(plan.takes(half, half) && plan.takes(1, 2 * half - 1) && !plan.takes(half, half + 1) && !plan.takes(1, 2 * half));
    }

    let reach = |la, lb| find_product_digits_within(la, lb, false).is_some();
    assert!(max_lb(|lb| reach(64, lb)) > 150_000 && reach(1000, 15_000) && reach(100, 120_000));
    assert!(max_lb(|lb| Product::is_guaranteed(64, lb) || Product::is_checked(64, lb)) > 2_000_000 && Product::is_checked(1000, 160_000));

    let mut rng = StdRng::seed_from_u64(37);
    for _ in 0..if RELEASE { 20_000 } else { 500 } {
        let top = if rng.gen() { 300_000 } else { 2_000_000 };
        let (la, lb) = (rng.gen_range(1..300_000), rng.gen_range(1..top));
        let least = find_product_digits(4 * (la + lb)).unwrap();
        let p = norm_product(la, lb);
        let guaranteed = find_product_digits_within(la, lb, false);
        let checked = find_product_digits_within(la, lb, true);
        let tier_least = least_plan(la, lb).map(|p| p.0);
        match Product::new(la, lb, &t) {
            Ok(_) if p <= max_norm_product(least) => assert_eq!(tier_least, Some(least)),
            Ok(_) if guaranteed.is_some() => {
                let d = tier_least.unwrap();
                assert!(Some(d) == guaranteed && d > least && p <= max_norm_product(d))
            }
            Ok(_) if checked.is_some() => {
                let d = tier_least.unwrap();
                assert!(Some(d) == checked && d >= least && p <= max_checked_norm_product(d));
            }
            Ok(_) => {
                let d = tier_least.unwrap();
                assert!(d == least && la.min(lb) <= max_v && Product::is_verifiable(la, lb));
            }
            Err(e) => assert!(e == FftError::Imprecise { len_a: la, len_b: lb } && la.min(lb) > max_v),
        }
        let plan = Product::new(la, lb, &t).ok().map(|plan| plan.digits());
        assert_eq!(plan, expected_plan(la, lb).map(|p| p.0), "{la} x {lb}");
        assert!(plan.is_none() || Product::is_guaranteed(la, lb) == (p <= max_norm_product(plan.unwrap())));
    }
    let e = FftError::Imprecise { len_a: max_v + 1, len_b: max_v + 1 };
    assert!(e.to_string().contains("262144") && e.to_string().contains("NTT"));
    let e = FftError::Unproven { len_a: 9000, len_b: 8000 };
    assert!(e.to_string().contains("9000") && e.to_string().contains("8000") && e.to_string().contains("NTT"));
    let e = FftError::VerificationFailed { len_a: 16_384, len_b: 16_384 };
    assert!(e.to_string().contains("16384") && e.to_string().contains("NTT"));
}

// PERF2-L2: a cost table moves a plan only to a size of its pair's own tier within the public
// lines, so every answer on lengths (`is_guaranteed`, `is_checked`, `Imprecise`, `TooLarge`) is the
// least size's, as before the table; `Product::new`, `new_in` and `table_len` plan the same size;
// and on a table without costs every plan is the least. Held for the backend's own table and, on
// every target (x86-64 under Rosetta included), for the M1's, the i7-8750H's and none, forced on
// this thread.
// Dense: every pair to 400 limbs (120 in debug), near-squares and skewed pairs to 20,000, lopsided
// pairs to `2^23`.
#[test]
fn test_cost_plans_keep_every_public_answer() {
    let own = product_costs();
    check_cost_plans(own);
    for costs in [&NEON_FCMA_COSTS, &AVX2_FMA_COSTS, &AVX512_COSTS, &NO_COSTS] {
        if !core::ptr::eq(costs, own) {
            force_product_costs(Some(costs));
            check_cost_plans(costs);
            force_product_costs(None);
        }
    }
}

fn check_cost_plans(costs: &'static ProductCosts) {
    assert!(core::ptr::eq(product_costs(), costs));
    let t = Tuning::default();
    let n = if RELEASE { 400 } else { 120 };
    let mut pairs: Vec<(usize, usize)> = (1..=n).flat_map(|la| (la..=n).map(move |lb| (la, lb))).collect();
    for la in 1..=if RELEASE { 20_000 } else { 2_000 } {
        pairs.extend([(la, la), (la, la + 1), (la, 2 * la + 1), (la, 7 * la + 3)]);
    }
    for la in [1, 2, 3, 5, 16, 64, 100, 333, 1000, 4096, 15_000] {
        let mut lb = 1usize;
        while lb < 1 << 23 {
            pairs.push((la, lb));
            lb += 1 + lb / if RELEASE { 256 } else { 32 };
        }
    }
    let huge = usize::MAX / 8;
    pairs.extend([
        (0, 5),
        (7, 0),
        (15_810, 15_810),
        (65_536, 65_536),
        (262_143, 262_143),
        (262_144, 262_144),
        (1, huge),
        (huge, huge),
        (1, usize::MAX - 1),
        (usize::MAX, 2),
    ]);
    let (mut moved, mut lent_checked) = (0, 0);
    let mut tables = Vec::new();
    for (i, &(la, lb)) in pairs.iter().enumerate() {
        let what = format!("{la} x {lb}");
        let p = norm_product(la, lb);
        let tier = |found: Option<(usize, u128)>| {
            found.map(|(_, k_sq)| {
                if norm_within(p, k_sq, EXACT_NORM_LIMIT) {
                    0u8
                } else if norm_within(p, k_sq, CHECKED_NORM_LIMIT) {
                    1u8
                } else {
                    2u8
                }
            })
        };
        if la == 0 || lb == 0 {
            assert!(Product::is_guaranteed(la, lb) && Product::new(la, lb, &t).unwrap().transform_len() == 0);
            continue;
        }
        let (least, plan) = (least_plan(la, lb), product_plan(la, lb));
        assert_eq!(plan, expected_plan(la, lb), "{what}");
        assert_eq!(tier(plan), tier(least), "{what}");
        let want = (tier(least) == Some(0), tier(least) == Some(1), tier(least) == Some(2));
        assert_eq!((Product::is_guaranteed(la, lb), Product::is_checked(la, lb), Product::is_verifiable(la, lb)), want, "{what}");
        let (Some(plan), Some(least)) = (plan, least) else {
            // Refused: `TooLarge` when no transform holds the limbs within lines, else `Imprecise`.
            let fits = la.checked_add(lb).is_some_and(has_product_size);
            let want = if fits {
                FftError::Imprecise { len_a: la, len_b: lb }
            } else {
                FftError::TooLarge { coefficients: (la - 1).saturating_add(lb) }
            };
            assert_eq!(Product::new(la, lb, &t).unwrap_err(), want, "{what}");
            assert_eq!(Product::table_len(la, lb, &t).unwrap_err(), want, "{what}");
            continue;
        };
        let limbs = (la + lb) as u128;
        assert!(plan.0 >= least.0 && (tier(Some(least)) != Some(1) || plan.1 <= least.1), "{what}");
        assert!(costs.moves() || plan == least, "{what}");
        let words = product_table_words(plan.0).unwrap() as u128;
        let scratch = product_scratch_words(plan.0).unwrap() as u128;
        assert!(words <= PRODUCT_TABLE_LINE.0 as u128 * limbs + PRODUCT_TABLE_LINE.1 as u128, "{what}");
        assert!(scratch <= PRODUCT_SCRATCH_LINE.0 as u128 * limbs + PRODUCT_SCRATCH_LINE.1 as u128, "{what}");
        let cached = Product::new(la, lb, &t).unwrap();
        assert_eq!(cached.transform_len(), plan.0 / 2, "{what}");
        assert_eq!(Product::table_len(la, lb, &t).unwrap(), words as usize, "{what}");
        assert!(cached.takes(la, lb) && cached.guarantees(la, lb) == want.0, "{what}");
        if i % 61 == 0 && la + lb <= 40_000 {
            tables.resize(words as usize, 0);
            let lent = Product::new_in(la, lb, &mut tables, &t).unwrap();
            assert_eq!((lent.transform_len(), lent.scratch_len()), (cached.transform_len(), cached.scratch_len()), "{what}");
            lent_checked += 1;
        }
        moved += usize::from(plan != least);
    }
    assert!(lent_checked > 100 && (moved > 0) == costs.moves(), "{moved} moved");
    // The moves the M1's table makes at these lengths (both `mul` and `sqr` measured 4-42% faster).
    if core::ptr::eq(costs, &NEON_FCMA_COSTS) {
        for (la, lb, least, fast) in [(7, 8, 15, 16), (30, 30, 60, 64), (50, 50, 100, 120), (90, 90, 180, 192), (3456, 3456, 6912, 7168)] {
            assert_eq!(least_plan(la, lb).unwrap().0, 4 * least, "{la} x {lb}");
            assert_eq!(Product::new(la, lb, &t).unwrap().transform_len(), 2 * fast, "{la} x {lb}");
        }
    }
    // The moves the i7-8750H's table makes at these lengths (both `mul` and `sqr` measured 5-64%
    // faster, in the generic and the native build alike).
    if core::ptr::eq(costs, &AVX2_FMA_COSTS) {
        for (la, lb, least, fast) in [(7, 8, 15, 16), (30, 30, 60, 64), (50, 50, 100, 112), (90, 90, 180, 192), (1728, 1728, 3456, 3584)] {
            assert_eq!(least_plan(la, lb).unwrap().0, 4 * least, "{la} x {lb}");
            assert_eq!(Product::new(la, lb, &t).unwrap().transform_len(), 2 * fast, "{la} x {lb}");
        }
    }
}

// The cost table follows the production backend (`by_arch!`'s mode before any test cap): the M1's
// on AArch64 with `fcma`, the Emerald Rapids table on x86-64 dispatching AVX-512, the i7-8750H's
// on x86-64 dispatching AVX2+FMA, none elsewhere. A test's `cap_lanes` changes the kernels, not
// the plan.
#[test]
fn test_cost_table_follows_the_production_backend() {
    let mode = production_mode();
    assert!(core::ptr::eq(product_costs(), costs_for_mode(mode)), "mode {mode}");
    let neon = cfg!(all(target_arch = "aarch64", target_feature = "fcma"));
    for m in [8, 4, 3, 2, 1] {
        let want: &ProductCosts = match m {
            2 if neon => &NEON_FCMA_COSTS,
            4 if cfg!(target_arch = "x86_64") => &AVX2_FMA_COSTS,
            8 if cfg!(target_arch = "x86_64") => &AVX512_COSTS,
            _ => &NO_COSTS,
        };
        assert!(core::ptr::eq(costs_for_mode(m), want), "mode {m}");
    }
    if neon {
        assert!(mode == 2 && product_costs().moves());
    }
    if cfg!(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma", not(target_feature = "avx512f"))) {
        assert!(mode == 4 && core::ptr::eq(product_costs(), &AVX2_FMA_COSTS));
    }
    if cfg!(all(target_arch = "x86_64", target_feature = "avx512f")) {
        assert!(mode == 8 && core::ptr::eq(product_costs(), &AVX512_COSTS));
    }
    // Measured tables move plans and chunk lopsided products (`cost_sweep chunks` held the
    // chunk model on each); unmeasured backends do neither.
    assert!(AVX2_FMA_COSTS.moves() && AVX512_COSTS.moves() && !NO_COSTS.moves() && NEON_FCMA_COSTS.moves());
    assert!(NEON_FCMA_COSTS.chunked() && AVX2_FMA_COSTS.chunked() && AVX512_COSTS.chunked() && !NO_COSTS.chunked());
    assert_eq!(ProductCostTable::chunks_active(), product_costs().chunked());
    let t = Tuning::default();
    let lens = [(30, 30), (90, 90), (3456, 3456)];
    let plans = || -> Vec<usize> { lens.iter().map(|&(la, lb)| Product::new(la, lb, &t).unwrap().transform_len()).collect() };
    let own = plans();
    for cap in [1, 2, 3, 4, 8, usize::MAX] {
        cap_lanes(cap);
        assert!(core::ptr::eq(product_costs(), costs_for_mode(mode)), "cap {cap}");
        assert_eq!(plans(), own, "cap {cap}");
    }
    cap_lanes(usize::MAX);
    // `dev`'s view of the same tables, as `examples/cost_sweep.rs` uses them.
    let (active, name) = ProductCostTable::active();
    assert_eq!(active.0, *product_costs().table());
    assert_eq!(name.is_some(), !core::ptr::eq(product_costs(), &NO_COSTS));
    let planner = active.planner();
    for (la, lb) in [(7, 8), (30, 30), (50, 50), (90, 90), (3456, 3456), (6400, 6401), (1000, 15_000), (0, 3)] {
        assert_eq!(planner.digits(la, lb), if la == 0 { Some(0) } else { product_plan(la, lb).map(|p| p.0) }, "{la} x {lb}");
        assert_eq!(CostPlanner::least_digits(la, lb), if la == 0 { Some(0) } else { least_plan(la, lb).map(|p| p.0) });
    }
    assert_eq!(planner.moves(), product_costs().moves());
}

// `ProductCostTable::to_rust` writes a table exactly as `bound.rs` holds it, and `parse` reads it
// back, so `examples/cost_sweep.rs`'s output pastes in as it is.
#[test]
fn test_cost_tables_print_as_bound_rs_writes_them() {
    let source = include_str!("bound.rs");
    for (table, name) in [
        (NEON_FCMA_COST, "NEON_FCMA_COST"),
        (AVX2_FMA_COST, "AVX2_FMA_COST"),
        (AVX512_COST, "AVX512_COST"),
    ] {
        let text = ProductCostTable(table).to_rust(name);
        assert!(source.contains(&text), "{text}");
        assert_eq!(ProductCostTable::parse(&text), Ok(ProductCostTable(table)));
    }
    let mut odd = NEON_FCMA_COST;
    odd[3][7] = 65_535;
    odd[9][0] = 1;
    let text = format!("// header\n{}// trailer\n", ProductCostTable(odd).to_rust("X"));
    assert_eq!(ProductCostTable::parse(&text), Ok(ProductCostTable(odd)));
    assert!(ProductCostTable::parse("").is_err());
    assert!(ProductCostTable::parse(&text.replace("/* 45 */", "/* 43 */")).is_err());
    assert!(ProductCostTable::parse(&text.replace("65535", "65536")).is_err());
    assert!(ProductCostTable::parse(&text.replacen("1331, ", "", 1)).is_err());
}

// `dev::product_forced`: a plan on a chosen size, as cost sweeps time it, refuses what no plan on
// that size takes and otherwise computes the products `Product::new`'s plan does, guaranteeing or
// checking as a plan on that size would.
#[test]
fn test_forced_product_plans() {
    use crate::dev::product_forced;
    let t = Tuning::default();
    let mut rng = StdRng::seed_from_u64(77);
    let refused = |la, lb, digits| product_forced(la, lb, digits, None, &t).unwrap_err() == FftError::Imprecise { len_a: la, len_b: lb };
    assert!(refused(30, 30, 4 * 63) && refused(30, 31, 4 * 60) && refused(30, 30, 4 * 60 + 2));
    assert!(refused(30, 30, 0) && refused(30, 30, usize::MAX - 3) && refused(usize::MAX, 2, 4 * 64));
    // A square past the `2^50` verifiable range of a size that holds it.
    assert!(refused(MAX_VERIFIABLE_SQUARE_LIMBS + 1, MAX_VERIFIABLE_SQUARE_LIMBS + 1, 4 * (1 << 20)));
    // Squares past `MAX_CHECKED_SQUARE_LIMBS` within `2^50` are now accepted.
    assert!(product_forced(16_000, 16_000, 4 * 32_768, None, &t).is_ok());
    assert_eq!(product_forced(0, 9, 4 * 64, None, &t).unwrap().transform_len(), 0);
    let shapes = [(30, 30, 60), (30, 30, 64), (30, 30, 120), (7, 8, 15), (7, 8, 16), (1, 1, 9), (90, 90, 192), (4097, 4097, 9216), (5000, 5000, 10_240)];
    for (la, lb, size) in shapes {
        let forced = product_forced(la, lb, 4 * size, None, &t).unwrap();
        let k = error_k(2 * size) as u128;
        assert_eq!(forced.transform_len(), 2 * size);
        assert_eq!(forced.guarantees(la, lb), norm_within(norm_product(la, lb), k * k, EXACT_NORM_LIMIT), "{la} x {lb} on {size}");
        let (a, b) = (random_limbs(la, &mut rng), random_limbs(lb, &mut rng));
        let mut out = vec![0u64; la + lb];
        let mut scratch = vec![0u64; forced.scratch_len()];
        forced.mul(&a, &b, &mut out, &mut scratch).unwrap();
        assert_eq!(out, schoolbook(&a, &b), "{la} x {lb} on {size}");
        if la == lb {
            forced.sqr(&a, &mut out, &mut scratch).unwrap();
            assert_eq!(out, schoolbook(&a, &a), "{la}^2 on {size}");
        }
    }
}

// A forced plan without chunks runs the whole product on its size, never the cost model's chunks, so
// a cost sweep times that size: on the M1 table (forced on this thread, every target), lopsided
// pairs a cached plan of the same digits chunks run whole forced, as `cost_sweep`'s entry pairs
// (`len_a` a power-of-two fraction of the size) do. Forced chunks run where they are guaranteed
// and fit, are refused at planning where they do not, and every product is the schoolbook one.
#[test]
fn test_forced_plans_chunk_only_when_asked() {
    use crate::dev::product_forced;
    use crate::product::CHUNKED_RUNS;
    let t = Tuning::default();
    let mut rng = StdRng::seed_from_u64(78);
    force_product_costs(Some(&NEON_FCMA_COSTS));
    let planner = ProductCostTable(NEON_FCMA_COST).planner();
    let runs = || CHUNKED_RUNS.with(|r| r.get());
    let mut shapes = vec![(100, 10_000), (256, 4096), (1, 3000), (64, 960)];
    shapes.push(if RELEASE { (2048, 30_720) } else { (512, 7680) });
    for (la, lb) in shapes {
        let cached = Product::new(la, lb, &t).unwrap();
        let digits = cached.transform_len() * 2;
        let chunks = planner.chunks(la, lb, digits);
        assert!(chunks.is_some(), "{la} x {lb}: the model chunks it");
        let (a, b) = (random_limbs(la, &mut rng), random_limbs(lb, &mut rng));
        let want = schoolbook(&a, &b);
        let mut out = vec![0u64; la + lb];
        let mut scratch = vec![0u64; cached.scratch_len()];
        let before = runs();
        cached.mul(&a, &b, &mut out, &mut scratch).unwrap();
        assert!(runs() == before + 1 && out == want, "{la} x {lb} cached");
        let whole = product_forced(la, lb, digits, None, &t).unwrap();
        for (x, y) in [(&a, &b), (&b, &a)] {
            let before = runs();
            whole.mul(x, y, &mut out, &mut scratch).unwrap();
            assert!(runs() == before && out == want, "{la} x {lb} forced whole");
        }
        let fixed = product_forced(la, lb, digits, chunks, &t).unwrap();
        let before = runs();
        fixed.mul(&b, &a, &mut out, &mut scratch).unwrap();
        assert!(runs() == before + 1 && out == want, "{la} x {lb} forced chunks");
        // A square, and a pair whose short operand the chunks do not hold, run whole.
        let before = runs();
        fixed.sqr(&a, &mut out[..2 * la], &mut scratch).unwrap();
        let (chunk_digits, c) = chunks.unwrap();
        let long_short = chunk_digits / 4 - c + 1;
        if fixed.takes(long_short, lb) {
            let x = random_limbs(long_short, &mut rng);
            let mut out = vec![0u64; long_short + lb];
            fixed.mul(&x, &b, &mut out, &mut scratch).unwrap();
            assert_eq!(out, schoolbook(&x, &b), "{la} x {lb}: {long_short} x {lb}");
        }
        assert_eq!(runs(), before, "{la} x {lb}: forced chunks that do not hold ran");
        // Chunks the pair's short operand overflows, or past the plan's scratch, or not a size.
        let refused = |chunks| product_forced(la, lb, digits, Some(chunks), &t).unwrap_err() == FftError::Imprecise { len_a: la, len_b: lb };
        assert!(refused((chunk_digits, chunk_digits / 4 - la + 1)) && refused((chunk_digits, 0)));
        assert!(refused((digits, 1)) && refused((chunk_digits + 4, c)) && refused((chunk_digits - 2, 1)));
    }
    // `cost_sweep`'s entry pairs (where the size takes them) on sizes the M1 table would chunk
    // them on: whole.
    let (mut entries, mut chunkable) = (0, 0);
    for size in [2048usize, 4096, 15_360, if RELEASE { 65_536 } else { 6144 }] {
        for la in [size / 8, size / 16, size / 32, size / 64] {
            let Ok(whole) = product_forced(la, size - la, 4 * size, None, &t) else { continue };
            let whole = whole.with_verification(Verification::Bits40);
            entries += 1;
            chunkable += usize::from(planner.chunks(la, size - la, 4 * size).is_some());
            let (a, b) = (random_limbs(la, &mut rng), random_limbs(size - la, &mut rng));
            let (mut out, mut scratch) = (vec![0u64; size], vec![0u64; whole.scratch_len()]);
            let before = runs();
            whole.mul(&a, &b, &mut out, &mut scratch).unwrap();
            assert_eq!(runs(), before, "{la} x {} on {size}", size - la);
        }
    }
    assert!(entries >= 12 && chunkable >= 6, "{entries} entry pairs, {chunkable} the model chunks");
    force_product_costs(None);
}

// `CostPlanner::splits` cuts each limb sum into runs of `len_a` that every table plans alike, so
// `cost_sweep` finds every move a table makes from one pair a run. Every `len_a` of every sum to
// 1200 limbs (300 in debug) and sampled ones past it, to `2^20`, plan as their run's last on the M1
// table, on perturbed copies of it (each entry scaled by 0.8-1.2) and on none, least and moved.
#[test]
fn test_cost_plan_splits_cover_every_plan() {
    let mut rng = StdRng::seed_from_u64(79);
    let mut planners = vec![ProductCostTable(NEON_FCMA_COST).planner(), ProductCostTable([[0; COST_TWOS]; FFT_ODD_PARTS.len()]).planner()];
    for _ in 0..if RELEASE { 4 } else { 1 } {
        let mut table = NEON_FCMA_COST;
        table.iter_mut().flatten().filter(|e| **e != 0).for_each(|e| *e = (*e as f64 * rng.gen_range(0.8..1.2)) as u16);
        planners.push(ProductCostTable(table).planner());
    }
    let dense = if RELEASE { 1200 } else { 300 };
    let mut sums: Vec<usize> = (0..=dense).collect();
    for _ in 0..if RELEASE { 3000 } else { 200 } {
        sums.push(rng.gen_range(dense..1 << 20));
    }
    let (mut runs, mut checked) = (0, 0);
    for limbs in sums {
        let splits = CostPlanner::splits(limbs);
        assert_eq!(splits.is_empty(), limbs < 2, "{limbs}");
        assert!(splits.first().is_none_or(|&s| s == 1) && splits.windows(2).all(|w| w[0] < w[1]) && splits.last().is_none_or(|&s| s <= limbs / 2));
        runs += splits.len();
        let half = limbs / 2;
        let lens: Vec<usize> = if limbs <= dense { (1..=half).collect() } else { (0..40).map(|_| rng.gen_range(1..=half)).chain(splits.iter().flat_map(|&s| [s - 1, s])).filter(|&la| la >= 1).collect() };
        for la in lens {
            let run = splits.partition_point(|&s| s <= la);
            let last = splits.get(run).map_or(half, |&next| next - 1);
            assert!(splits[run - 1] <= la && la <= last, "{limbs}: {la}");
            let plan = |la: usize| (CostPlanner::least_digits(la, limbs - la), planners.iter().map(|p| p.digits(la, limbs - la)).collect::<Vec<_>>());
            assert_eq!(plan(la), plan(last), "{la} x {} plans as {last} x {}", limbs - la, limbs - last);
            checked += 1;
        }
    }
    assert!(runs > 2000 && checked > if RELEASE { 300_000 } else { 30_000 }, "{runs} runs, {checked} pairs");
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
#[should_panic(expected = "does not take")]
fn test_products_past_the_bound_panic() {
    let plan = Product::new(MAX_VERIFIABLE_SQUARE_LIMBS, MAX_VERIFIABLE_SQUARE_LIMBS, &Tuning::default()).unwrap();
    let l = MAX_VERIFIABLE_SQUARE_LIMBS + 1;
    let a = vec![u64::MAX; l];
    let mut out = vec![0u64; 2 * l];
    let mut scratch = vec![0u64; plan.scratch_len()];
    let _ = plan.sqr(&a, &mut out, &mut scratch);
}

fn random_limbs(n: usize, rng: &mut StdRng) -> Vec<u64> {
    let mut x: Vec<u64> = (0..n).map(|_| rng.gen()).collect();
    x[n - 1] |= 1;
    x
}

#[test]
fn test_checked_products_of_random_operands() {
    let t = Tuning::default();
    let mut rng = StdRng::seed_from_u64(41);
    let mut shapes: Vec<(usize, usize)> = if RELEASE {
        [4097, 6000, 8192, 12_288, MAX_CHECKED_SQUARE_LIMBS].iter().map(|&l| (l, l)).collect()
    } else {
        vec![(4097, 4097)]
    };
    if RELEASE {
        shapes.extend([1000, 4096, 8192].iter().map(|&la| (la, max_lb(|lb| Product::is_guaranteed(la, lb) || Product::is_checked(la, lb)))));
    }
    for (la, lb) in shapes {
        let plan = Product::new(la, lb, &t).unwrap();
        assert!(norm_product(la, lb) > max_norm_product(plan.digits()), "{la} x {lb} is guaranteed");
        let (a, b) = (random_limbs(la, &mut rng), random_limbs(lb, &mut rng));
        let mut runs = vec![(Some(b.as_slice()), schoolbook(&a, &b))];
        if la == lb {
            runs.push((None, schoolbook(&a, &a)));
        }
        let mut scratch = vec![0u64; plan.scratch_len()];
        for (b, want) in &runs {
            let mut out = vec![0u64; la + lb];
            each_backend(|_, on| {
                out.fill(0);
                let top = match b {
                    Some(b) => plan.mul(&a, b, &mut out, &mut scratch),
                    None => plan.sqr(&a, &mut out, &mut scratch),
                };
                let what = format!("{la} x {lb} {} ({on})", if b.is_some() { "mul" } else { "sqr" });
                assert_eq!(top, Ok(0), "{what}");
                assert!(out == *want, "{what}: wrong product");
            });
        }
    }
}

#[test]
fn test_checked_products_of_large_digits() {
    let l = 8192;
    let plan = Product::new(l, l, &Tuning::default()).unwrap();
    let m = plan.digits() / 2;
    assert_eq!(plan.digits(), 1 << 16);
    let mut rng = StdRng::seed_from_u64(43);
    let mut d: Vec<i32> = (0..4 * l).map(|_| if rng.gen() { MAX } else { -MAX - 1 }).collect();
    d[4 * l - 1] = MAX;
    let sq = |d: &[i32]| d.iter().map(|&x| (x as i64 * x as i64) as u128).sum::<u128>();
    let mut scratch = vec![0u64; plan.scratch_len()];

    let a = limbs_from_digits(&d);
    assert!(operand_bound(m, sq(&d), sq(&d)) >= 1.0);
    let unproven = Err(FftError::Unproven { len_a: l, len_b: l });
    each_backend(|_, _| {
        let mut out = vec![7u64; 2 * l];
        assert_eq!(plan.sqr(&a, &mut out, &mut scratch), unproven);
        assert_eq!(plan.mul(&a, &a, &mut out, &mut scratch), unproven);
        assert!(out.iter().all(|&x| x == 7), "an early `Unproven` wrote to `out`");
        let b = random_limbs(l, &mut rng);
        assert_eq!(plan.mul(&a, &b, &mut out, &mut scratch), Ok(0));
        check_mod_m61(&a, &b, &out, "large * random");
    });

    let (mut proven, mut false_negatives) = (0, 0);
    for target in [0.55, 0.8, 0.95, 0.99, 0.995, 0.999, 0.9999, 0.99999] {
        let (mut zeroed, mut norm) = (0, sq(&d));
        while operand_bound(m, norm, norm) >= target {
            norm -= (d[zeroed] as i64 * d[zeroed] as i64) as u128;
            zeroed += 1;
        }
        let mut e = d.clone();
        e[..zeroed].fill(0);
        let bound = operand_bound(m, norm, norm);
        assert!(bound >= 0.5 && bound < target);
        let a = limbs_from_digits(&e);
        let want = if RELEASE { Some(schoolbook(&a, &a)) } else { None };
        let check = |out: &[u64], what: &str| match &want {
            Some(want) => assert!(out == want.as_slice(), "{what}: wrong product"),
            None => check_mod_m61(&a, &a, out, what),
        };
        each_backend(|_, on| {
            let mut out = vec![0u64; 2 * l];
            let (_, dist) = product_raw(&plan, &a, None, &mut out, &mut scratch);
            check(&out, &format!("bound {bound}"));
            let got = plan.sqr(&a, &mut out, &mut scratch);
            let what = format!("bound {bound:.6}, distance {dist:.6} ({on})");
            if bound + dist < 1.0 {
                assert_eq!(got, Ok(0), "{what}");
                check(&out, &what);
                proven += 1;
            } else {
                assert_eq!(got, unproven, "{what}");
                // Late formal post-check failure falls back to probabilistic verification when opted in.
                let mut vout = vec![0u64; 2 * l];
                assert_eq!(plan.with_verification(Verification::Bits120).sqr(&a, &mut vout, &mut scratch), Ok(0), "{what} prob");
                check(&vout, &format!("{what} prob"));
                false_negatives += 1;
            }
        });
    }
    println!("checked range: {proven} proven by rounding, {false_negatives} false negatives");
    assert!(proven > 0 && false_negatives > 0, "both outcomes of the check are exercised");
}

// End-to-end probabilistic product extension past `MAX_CHECKED_SQUARE_LIMBS` (`16,384` limbs in
// debug and release; `65,536` limbs in release, matching `docs/fft_product_accuracy.md`):
// pseudorandom + 6 structured families across `Bits40..Bits200`, lopsided extended pairs, and
// fault injection across low/mid/high/top limbs confirming `VerificationFailed` and `out[least..]`
// preservation.
#[test]
fn test_probabilistic_products_past_checked_boundary() {
    let t = Tuning::default();
    let mut rng = StdRng::seed_from_u64(99);
    let sizes: &[usize] = if RELEASE { &[16_384, 65_536] } else { &[16_384] };
    let tiers = [
        Verification::Bits40,
        Verification::Bits80,
        Verification::Bits120,
        Verification::Bits160,
        Verification::Bits200,
    ];
    for &n in sizes {
        let exact = Product::new(n, n, &t).unwrap();
        assert!(Product::is_verifiable(n, n));
        let mut scratch = vec![0u64; exact.scratch_len()];
        let mut out = vec![0u64; 2 * n];

        // 1 pseudorandom pair + 6 structured families (matching `docs/fft_product_accuracy.md`).
        let rand_a = random_limbs(n, &mut rng);
        let rand_b = random_limbs(n, &mut rng);
        let all_ones = vec![u64::MAX; n];
        let all_7fff = vec![0x7FFF_7FFF_7FFF_7FFFu64; n];
        let alt_balanced: Vec<u64> = (0..n).map(|i| if i % 2 == 0 { 0x7FFF_7FFF_7FFF_7FFF } else { 0x8000_8000_8000_8000 }).collect();
        let mut sparse = vec![0u64; n];
        for i in (0..n).step_by(257) {
            sparse[i] = 0xDEAD_BEEF_CAFE_BABEu64.rotate_left((i & 63) as u32);
        }
        sparse[n - 1] = 1;
        let mut pow2_like = vec![0u64; n];
        pow2_like[0] = 1;
        pow2_like[n / 2] = 1 << 32;
        pow2_like[n - 1] = 1 << 63;
        let ramp: Vec<u64> = (0..n).map(|i| (i as u64 + 1).wrapping_mul(0x0001_0001_0001_0001)).collect();

        let cases: [(&str, &[u64], &[u64]); 7] = [
            ("pseudorandom", &rand_a, &rand_b),
            ("all_ones", &all_ones, &all_ones),
            ("all_7fff", &all_7fff, &all_7fff),
            ("alt_balanced", &alt_balanced, &alt_balanced),
            ("sparse", &sparse, &rand_b),
            ("pow2_like", &pow2_like, &all_ones),
            ("ramp", &ramp, &rand_a),
        ];

        for (ci, (name, a, b)) in cases.iter().enumerate() {
            let tier = tiers[ci % tiers.len()];
            let prob = exact.with_verification(tier);
            out.fill(0);
            let res = if core::ptr::eq(*a, *b) {
                prob.sqr(a, &mut out, &mut scratch)
            } else {
                prob.mul(a, b, &mut out, &mut scratch)
            };
            assert_eq!(res, Ok(0), "{n} {name} ({tier:?})");
            check_mod_m61(a, b, &out, &format!("{n} {name} ({tier:?})"));
            // All-ones square has exact closed form: `B^(2n) - 2 B^n + 1`.
            if *name == "all_ones" {
                assert_eq!(out[0], 1);
                assert!(out[1..n].iter().all(|&w| w == 0));
                assert_eq!(out[n], u64::MAX - 1);
                assert!(out[n + 1..].iter().all(|&w| w == u64::MAX));
            }
            // Minimum-length `out` returns `top` separately, and must match full `out`.
            if ci == 0 || *name == "all_7fff" {
                let mut short = vec![0u64; 2 * n - 1];
                let top = prob.mul(a, b, &mut short, &mut scratch).unwrap();
                assert_eq!(&short[..], &out[..2 * n - 1]);
                assert_eq!(top, out[2 * n - 1]);
            }
        }

        // Under `Verification::Exact`, worst-digit `all_7fff` is rejected before any transform
        // with `out` untouched; under `Bits120` it runs and succeeds.
        out.fill(0x55AA_55AA_55AA_55AA);
        assert_eq!(exact.sqr(&all_7fff, &mut out, &mut scratch), Err(FftError::Unproven { len_a: n, len_b: n }));
        assert!(out.iter().all(|&w| w == 0x55AA_55AA_55AA_55AA), "early Exact Unproven wrote out");
    }

    // Fault injection: corrupting any limb (low, mid, high, or separate `top` limb) must return
    // `VerificationFailed` and leave `out[least..]` untouched.
    let n = 16_384;
    let prob = Product::new(n, n, &t).unwrap().with_verification(Verification::Bits120);
    let a = vec![0x7FFF_7FFF_7FFF_7FFFu64; n];
    let least = 2 * n - 1;
    let mut scratch = vec![0u64; prob.scratch_len()];
    let mut out = vec![0xA5A5_A5A5_A5A5_A5A5u64; least + 5];
    for target in [0, 31, 32, n, least - 1, least] {
        out[least..].fill(0xA5A5_A5A5_A5A5_A5A5);
        inject_fault(Some((target, 1u64 << 19)));
        let res = prob.sqr(&a, &mut out, &mut scratch);
        inject_fault(None);
        assert_eq!(res, Err(FftError::VerificationFailed { len_a: n, len_b: n }), "fault at {target}");
        assert!(out[least..].iter().all(|&w| w == 0xA5A5_A5A5_A5A5_A5A5), "fault at {target} touched past least");
    }

    // Lopsided verifiable product on a lent plan (runs whole, no chunking).
    let (la, lb) = if RELEASE { (2000, 100_000) } else { (1000, 20_000) };
    let mut tables = vec![0u64; Product::table_len(la, lb, &t).unwrap()];
    let lent = Product::new_in(la, lb, &mut tables, &t).unwrap().with_verification(Verification::Bits80);
    let (a, b) = (vec![0x7FFF_7FFF_7FFF_7FFFu64; la], vec![0x7FFF_7FFF_7FFF_7FFFu64; lb]);
    let mut out = vec![0u64; la + lb];
    let mut scratch = vec![0u64; lent.scratch_len()];
    assert_eq!(lent.mul(&a, &b, &mut out, &mut scratch), Ok(0));
    check_mod_m61(&a, &b, &out, "lent lopsided verifiable");
}

// PERF2-L2's one checked-tier move on `COST_TARGET`: pairs whose least size is 13,824 limbs
// (`27 * 2^9`, checked only) take 14,336 (`7 * 2^11`, whose `K` is no larger), so their per-call
// check runs on a transform no other test multiplies on: near-squares from 6400 x 6401 to 6912^2
// and lopsided pairs out to 4096 x 9726 (6400^2 fits `25 * 2^9` and does not move), and the widest
// square the moved 6912^2 plan takes (7168^2). On it, as on the least size off `COST_TARGET`, random
// operands are proven by the cached plan and a lent one, and operands of maximal digits (random
// signs, all `2^15 - 1`, alternating) are `Ok` exactly when `B < 1/2` or `B + d < 1`, with `B` the
// a-priori bound and `d` the rounding distance of the transform taken; every `Ok` is the exact
// product. On the moved size even maximal digits keep `B` under 0.93 and `d` near 2% of `B`, so
// every call there is `Ok` (asserted): its refusals cannot be reached by real operands. The
// `B >= 1` branch (`Unproven` before any transform, `out` untouched) is a guard none of these shapes
// reaches; `test_checked_products_of_large_digits` covers it, and both sides of `B + d < 1`, on
// 65,536 digits. The sizes pinned here follow `PRODUCT_COST`: if a re-measured table no longer moves
// these pairs, move the test to the size it does. Release builds check against schoolbook; debug
// builds run one shape and one family and check mod `2^61 - 1` (a schoolbook is ~5e7 limb products).
#[test]
fn test_checked_products_on_the_moved_size() {
    let t = Tuning::default();
    let mut rng = StdRng::seed_from_u64(53);
    let shapes: &[(usize, usize)] =
        if RELEASE { &[(6401, 6401), (6400, 6401), (6656, 6656), (6912, 6912), (4096, 9726)] } else { &[(6401, 6401)] };
    let (least, moved) = (4 * 13_824, 4 * 14_336);
    let sign = |b: bool| if b { MAX } else { -MAX - 1 };
    let sq = |d: &[i32]| d.iter().map(|&x| (x as i64 * x as i64) as u128).sum::<u128>();
    let (mut proven, mut early, mut late, mut worst) = (0usize, 0usize, 0usize, 0.0f64);
    // The exact product in release builds (schoolbook), its residue mod `2^61 - 1` in debug ones.
    let reference = |a: &[u64], b: &[u64]| {
        let want = if RELEASE { Some(schoolbook(a, b)) } else { None };
        let (a, b) = (a.to_vec(), b.to_vec());
        move |out: &[u64], what: &str| match &want {
            Some(want) => assert!(out == want.as_slice(), "{what}: wrong product"),
            None => check_mod_m61(&a, &b, out, what),
        }
    };
    for &(la, lb) in shapes {
        let what = format!("{la} x {lb}");
        assert!(Product::is_checked(la, lb), "{what}");
        assert_eq!(least_plan(la, lb).map(|p| p.0), Some(least), "{what}");
        let plan = Product::new(la, lb, &t).unwrap();
        let pinned = if cost_target() { moved } else { least };
        assert_eq!(plan.digits(), pinned, "{what}: re-measured `PRODUCT_COST`? update this test's sizes");
        assert_eq!(Some(plan.digits()), expected_plan(la, lb).map(|p| p.0), "{what}");
        let m = plan.digits() / 2;
        let mut scratch = vec![0u64; plan.scratch_len()];

        // Random operands: proven on every backend, by the cached plan and a lent one.
        let mut tables = vec![0u64; Product::table_len(la, lb, &t).unwrap()];
        let lent = Product::new_in(la, lb, &mut tables, &t).unwrap();
        assert_eq!(lent.digits(), plan.digits(), "{what}");
        let (a, b) = (random_limbs(la, &mut rng), random_limbs(lb, &mut rng));
        let check = reference(&a, &b);
        let mut out = vec![0u64; la + lb];
        for (p, kind) in [(&plan, "cached"), (&lent, "lent")] {
            each_backend(|_, on| {
                out.fill(0);
                let what = format!("{what} random, {kind} ({on})");
                assert_eq!(p.mul(&a, &b, &mut out, &mut scratch), Ok(0), "{what}");
                check(&out, &what);
                proven += 1;
            });
        }

        // Maximal digits, on the pair's own lengths and (for 6912^2) on the plan's widest square.
        let mut pairs = vec![(la, lb)];
        let half = plan.digits() / 8;
        if la == 6912 && half != la {
            assert!(plan.takes(half, half) && !plan.takes(half, half + 1), "{what}");
            pairs.push((half, half));
        }
        for (pa, pb) in pairs {
            let families = |n: usize, rng: &mut StdRng| -> Vec<(&'static str, Vec<i32>)> {
                let mut fams = vec![
                    ("random signs", (0..4 * n).map(|_| sign(rng.gen())).collect::<Vec<i32>>()),
                    ("max", vec![MAX; 4 * n]),
                    ("alternating", (0..4 * n).map(|i| sign(i % 2 == 0)).collect()),
                ];
                fams.truncate(if RELEASE { 3 } else { 1 });
                for (_, d) in &mut fams {
                    d[4 * n - 1] = MAX;
                }
                fams
            };
            let (fa, fb) = (families(pa, &mut rng), families(pb, &mut rng));
            for ((name, da), (_, db)) in fa.iter().zip(&fb) {
                let square = pa == pb;
                let db = if square { da } else { db };
                let (a, b) = (limbs_from_digits(da), limbs_from_digits(db));
                let bound = operand_bound(m, sq(da), sq(db));
                let check = reference(&a, &b);
                let unproven = Err(FftError::Unproven { len_a: pa, len_b: pb });
                each_backend(|_, on| {
                    let what = format!("{pa} x {pb} {name}, bound {bound:.6} ({on})");
                    let mut out = vec![0u64; pa + pb];
                    let (_, dist) = product_raw(&plan, &a, Some(&b), &mut out, &mut scratch);
                    worst = worst.max(dist / bound);
                    let mut calls = Vec::new();
                    out.fill(7);
                    calls.push(plan.mul(&a, &b, &mut out, &mut scratch));
                    if calls[0].is_ok() {
                        check(&out, &format!("{what} mul"));
                    }
                    let mut untouched = out.iter().all(|&x| x == 7);
                    if square {
                        out.fill(7);
                        calls.push(plan.sqr(&a, &mut out, &mut scratch));
                        if calls[1].is_ok() {
                            check(&out, &format!("{what} sqr"));
                        }
                        untouched &= out.iter().all(|&x| x == 7);
                    }
                    for got in calls {
                        if bound >= 1.0 {
                            assert_eq!(got, unproven, "{what}");
                            assert!(untouched, "{what}: an early `Unproven` wrote to `out`");
                            early += 1;
                        } else if bound < 0.5 || bound + dist < 1.0 {
                            assert_eq!(got, Ok(0), "{what}, distance {dist:.6}");
                            proven += 1;
                        } else {
                            assert_eq!(got, unproven, "{what}, distance {dist:.6}");
                            late += 1;
                        }
                    }
                    assert!(!cost_target() || bound < 0.93, "{what}");
                });
            }
        }
    }
    println!(
        "moved checked size: {proven} proven, {early} Unproven before the transforms, {late} after them; worst distance {worst:.4} of the bound"
    );
    assert!(proven > 0 && (!cost_target() || early + late == 0));
}

#[test]
fn test_digit_norms_are_exact() {
    let limbs: usize = if RELEASE { (3 << 19) + 3 } else { (1 << 18) + 3 };
    let mut z = vec![Complex::ZERO; 2 * limbs + 1];
    z[2 * limbs] = Complex::new(1e6, 1e6);
    let mut want = 0u128;
    let mut rng = StdRng::seed_from_u64(47);
    for (i, x) in z.iter_mut().flat_map(|c| [&mut c.re, &mut c.im]).take(4 * limbs).enumerate() {
        let v: i64 = if i % 2 == 0 { 65_535 } else { rng.gen_range(-32_768..=32_767) };
        *x = v as f64;
        want += (v * v) as u128;
    }
    each_backend(|_, on| assert_eq!(digit_norm_sq(&z, limbs), want, "{on}"));
    assert!(!RELEASE || want > 1 << 53);
}

// -----------------------------------------------------------------------------
// Spectrum exactness proof conformance
// -----------------------------------------------------------------------------

#[test]
fn test_spectrum_constants_cover_derivations() {
    let to_u = |units: u64| units as f64 / 65_536.0;
    let beta = 2f64.sqrt() / 2.0 + 2f64.powi(-30);
    let gamma = 1.0 + 2f64.sqrt() * (1.0 + U);
    let beta_w = 2.0 * beta + beta * beta * U + gamma * (1.0 + beta * U).powi(2);
    let csqr_g = 5f64.sqrt();
    let cmadd_acc = 2.0 + U;
    let cmadd_term = (1.0 + 5f64.sqrt() * (1.0 + 2.0 * U)).max(gamma + 1.0 + gamma * U);
    let comp2 = |a: f64, b: f64| a + b + a * b * U;
    let comp3 = |a: f64, b: f64, c: f64| comp2(comp2(a, b), c);
    let checks = [
        ("BETA", BETA, beta),
        ("GAMMA", GAMMA, gamma),
        ("BETA_W", BETA_W, beta_w),
        ("CSQR_GAMMA", CSQR_GAMMA, csqr_g),
        ("CMADD_ACC", CMADD_ACC, cmadd_acc),
        ("CMADD_TERM", CMADD_TERM, cmadd_term),
        ("PLAIN_MUL_GEN_FRESH", PLAIN_MUL_GEN_FRESH, comp2(gamma, 1.0)),
        ("PLAIN_MUL_GEN_ACC", PLAIN_MUL_GEN_ACC, comp2(gamma, 2.0 + U)),
        ("PLAIN_SQR_GEN_FRESH", PLAIN_SQR_GEN_FRESH, comp2(csqr_g, 1.0)),
        ("PLAIN_SQR_GEN_ACC", PLAIN_SQR_GEN_ACC, comp2(csqr_g, 2.0 + U)),
        ("SHIFT_FRESH", SHIFT_FRESH, comp2(beta_w, gamma)),
        ("SHIFT_ACC_TERM", SHIFT_ACC_TERM, comp2(beta_w, cmadd_term)),
        ("MUL_SHIFT_FRESH", MUL_SHIFT_FRESH, comp3(gamma, beta_w, gamma)),
        ("MUL_SHIFT_ACC_TERM", MUL_SHIFT_ACC_TERM, comp3(gamma, beta_w, cmadd_term)),
        ("SQR_SHIFT_FRESH", SQR_SHIFT_FRESH, comp3(csqr_g, beta_w, gamma)),
        ("SQR_SHIFT_ACC_TERM", SQR_SHIFT_ACC_TERM, comp3(csqr_g, beta_w, cmadd_term)),
        // Post-scaled (`!is_prescaled`): `fl(pw * s)` adds `u`; `fl(fl(pw * s) + a)` adds `2u + u^2` to the term.
        ("SHIFT_POST_FRESH", crate::bound::SHIFT_POST_FRESH, comp3(beta_w, gamma, 1.0)),
        ("SHIFT_POST_ACC_TERM", crate::bound::SHIFT_POST_ACC_TERM, comp3(beta_w, gamma, 2.0 + U)),
        ("MUL_SHIFT_POST_FRESH", crate::bound::MUL_SHIFT_POST_FRESH, comp2(comp3(gamma, beta_w, gamma), 1.0)),
        ("MUL_SHIFT_POST_ACC_TERM", crate::bound::MUL_SHIFT_POST_ACC_TERM, comp2(comp3(gamma, beta_w, gamma), 2.0 + U)),
        ("SQR_SHIFT_POST_FRESH", crate::bound::SQR_SHIFT_POST_FRESH, comp2(comp3(csqr_g, beta_w, gamma), 1.0)),
        ("SQR_SHIFT_POST_ACC_TERM", crate::bound::SQR_SHIFT_POST_ACC_TERM, comp2(comp3(csqr_g, beta_w, gamma), 2.0 + U)),
    ];
    for (name, committed, derived) in checks {
        let got = to_u(committed);
        assert!(got >= derived, "{name}: committed {got:.9}u below derived {derived:.9}u");
        assert!(got < derived + 1e-3, "{name}: committed {got:.9}u loose vs derived {derived:.9}u");
    }

    // PERF-M2 chain slack (`bound.rs` lemma): `CHAIN_SLACK >= (1 + u)^(CHAIN_DEPTH + 2)`, in units of
    // `u` above 1: the binomial sum `sum_j C(m, j) u^(j - 1)` (terms past `j = 3` are below `2^-150`).
    let m = (CHAIN_DEPTH + 2) as f64;
    let slack_u = (CHAIN_SLACK - 1.0) / U;
    let pow_u = m + m * (m - 1.0) / 2.0 * U + m * (m - 1.0) * (m - 2.0) / 6.0 * U * U;
    assert!(slack_u >= pow_u + 1e-9, "CHAIN_SLACK: {slack_u}u above 1 below (1 + u)^{m} = 1 + {pow_u}u");
    assert!(slack_u <= pow_u + 1.0 + 1e-9, "CHAIN_SLACK: {slack_u}u loose vs {pow_u}u");
    // `CHAIN_FLOOR >= (CHAIN_UNDERFLOWS (1 + u)^(CHAIN_DEPTH + 1) + 1) t`, `t = 2^-1075`, in units of `t`.
    let floor_t = (CHAIN_FLOOR.to_bits() * 2) as f64;
    let need_t = CHAIN_UNDERFLOWS as f64 * (1.0 + U).powi(CHAIN_DEPTH as i32 + 1) * SLACK + 1.0;
    assert!(CHAIN_FLOOR.to_bits() < 1 << 52 && floor_t >= need_t, "CHAIN_FLOOR: {floor_t}t below {need_t}t");
    assert!(floor_t <= 2.0 * need_t, "CHAIN_FLOOR: {floor_t}t loose vs {need_t}t");
}

// PERF-M2: `bound::Ub` on a tracking value. It computes the same bits as the `f64` instance and
// carries the `bound.rs` lemma's chain depth `k` and underflow count `f`, panicking on any step the
// lemma does not cover: an underflow met by a factor other than an exact constant `<= 1`, an inexact or
// sub-unit divisor, a `finish` past `CHAIN_DEPTH` / `CHAIN_UNDERFLOWS`, or a root of a chain.
#[derive(Clone, Copy, Debug)]
struct ChainUb {
    v: f64,
    k: u32,
    f: u32,
    exact: bool,
    small: bool,
}

thread_local! {
    // Deepest `(k, f)` any `finish` saw.
    static CHAIN_WORST: std::cell::Cell<(u32, u32)> = const { std::cell::Cell::new((0, 0)) };
}

impl ChainUb {
    fn stored(v: f64) -> Self {
        ChainUb { v, k: 0, f: 0, exact: false, small: false }
    }
}

impl Ub for ChainUb {
    const ZERO: Self = ChainUb { v: 0.0, k: 0, f: 0, exact: true, small: true };
    const INF: Self = ChainUb { v: f64::INFINITY, k: 0, f: 0, exact: false, small: false };
    fn exact(v: f64) -> Self {
        ChainUb { v, k: 0, f: 0, exact: true, small: false }
    }
    fn konst(v: f64) -> Self {
        ChainUb { v, k: 0, f: 0, exact: true, small: (0.0..=1.0).contains(&v) }
    }
    fn v(self) -> f64 {
        self.v
    }
    fn add(self, o: Self) -> Self {
        ChainUb { v: self.v + o.v, k: self.k.max(o.k) + 1, f: self.f + o.f, exact: false, small: false }
    }
    fn mul(self, o: Self) -> Self {
        assert!(self.f == 0 || o.small, "an underflow amplified: {self:?} * {o:?}");
        assert!(o.f == 0 || self.small, "an underflow amplified: {self:?} * {o:?}");
        ChainUb { v: self.v * o.v, k: self.k + o.k + 1, f: self.f + o.f + 1, exact: false, small: false }
    }
    fn div(self, o: Self) -> Self {
        assert!(o.exact && o.v >= 1.0, "divisor not exact or below 1: {self:?} / {o:?}");
        ChainUb { v: self.v / o.v, k: self.k + 1, f: self.f + 1, exact: false, small: false }
    }
    fn min(self, o: Self) -> Self {
        ChainUb { v: f64::min(self.v, o.v), k: self.k.max(o.k), f: self.f.max(o.f), exact: false, small: false }
    }
    fn finish(self) -> Self {
        assert!(self.k <= CHAIN_DEPTH && self.f <= CHAIN_UNDERFLOWS, "chain past the slack: {self:?}");
        CHAIN_WORST.with(|w| {
            let (k, f) = w.get();
            w.set((k.max(self.k), f.max(self.f)));
        });
        ChainUb::stored(self.v * CHAIN_SLACK + CHAIN_FLOOR)
    }
    fn sqrt_up(self) -> Self {
        assert!(self.k == 0 && self.f == 0, "root of an unfinished chain: {self:?}");
        ChainUb::stored(crate::simd::up_sqrt(self.v))
    }
}

fn chain_of(e: SpectrumError) -> SpectrumErrorOf<ChainUb> {
    let s = ChainUb::stored;
    SpectrumErrorOf {
        a1: s(e.a1),
        a2: s(e.a2),
        ainf: s(e.ainf),
        e1: s(e.e1),
        e2: s(e.e2),
        einf: s(e.einf),
        exact_int: e.exact_int,
        exact_real: e.exact_real,
    }
}

// Every stored field is a rounded-up bound, and the bits match the `f64` instance.
fn assert_chain_matches(what: &str, got: SpectrumErrorOf<ChainUb>, want: SpectrumError) {
    let fields = [
        (got.a1, want.a1),
        (got.a2, want.a2),
        (got.ainf, want.ainf),
        (got.e1, want.e1),
        (got.e2, want.e2),
        (got.einf, want.einf),
    ];
    for (i, (g, w)) in fields.into_iter().enumerate() {
        assert!(g.k == 0 && g.f == 0, "{what}: field {i} stored unrounded: {g:?}");
        assert_eq!(g.v.to_bits(), w.to_bits(), "{what}: field {i} bits {} vs {}", g.v, w);
    }
    assert_eq!((got.exact_int, got.exact_real), (want.exact_int, want.exact_real), "{what}: flags");
}

// Every `SpectrumError` chain, on every branch (fresh, square, shifted, power-of-two and prescaled
// scales) over stored states from subnormal to the `2^500` ceiling, stays within the slack and stores
// only rounded-up bounds.
#[test]
fn test_spectrum_chains_within_slack() {
    let mut rng = StdRng::seed_from_u64(0x5EC7_C4A1);
    let p2 = |e: i32| 2f64.powi(e);
    let pool = [0.0, f64::from_bits(1), p2(-1060), p2(-1000), p2(-600), 1e-30, 1.0, 3.7, 1e30, p2(400), p2(499)];
    let pick = |rng: &mut StdRng| -> f64 {
        if rng.gen_bool(0.3) {
            pool[rng.gen_range(0..pool.len())]
        } else {
            let e = rng.gen_range(-1074..499);
            // `2^e` for `e >= -1022`, else a subnormal.
            let base = if e >= -1022 { p2(e) } else { f64::from_bits(1u64 << (e + 1074)) };
            base * rng.gen_range(1.0..2.0)
        }
    };
    let state = |rng: &mut StdRng| SpectrumError {
        a1: pick(rng),
        a2: pick(rng),
        ainf: pick(rng),
        e1: pick(rng),
        e2: pick(rng),
        einf: pick(rng),
        exact_int: rng.gen_bool(0.5),
        exact_real: rng.gen_bool(0.5),
    };
    let scales = [1.0, -1.0, 2.0, -0.5, 3.0, -1e-200, 1e200, p2(-600), p2(600), f64::from_bits(1), 0.0];
    let sizes = [1usize, 2, 12, 1024, 3 << 20];
    let trials = if RELEASE { 400 } else { 60 };
    for t in 0..trials {
        let (acc, x, y) = (state(&mut rng), state(&mut rng), state(&mut rng));
        let (acc_c, x_c, y_c) = (chain_of(acc), chain_of(x), chain_of(y));
        let meas: Vec<f64> = (0..4).map(|_| if rng.gen_bool(0.2) { 0.0 } else { pick(&mut rng) }).collect();
        let (mx, my, sum, max) = (meas[0], meas[1], meas[2], meas[3]);
        for &n in &sizes {
            let what = format!("trial {t}, n {n}");
            let (mut a, mut b) = (acc, acc_c);
            a.tighten_measured(n, sum, max);
            b.tighten_measured(n, sum, max);
            assert_chain_matches(&format!("{what}: tighten_measured"), b, a);
            let (mut a, mut b) = (acc, acc_c);
            a.normalize(n);
            b.normalize(n);
            assert_chain_matches(&format!("{what}: normalize"), b, a);
            for sqr in [false, true] {
                let want = SpectrumError::product(x, y, n, sqr, mx, my, sum, max);
                let got = SpectrumErrorOf::<ChainUb>::product(x_c, y_c, n, sqr, mx, my, sum, max);
                assert_chain_matches(&format!("{what}: product sqr {sqr}"), got, want);
            }
            for &scale in &scales {
                for fresh in [false, true] {
                    for shifted in [false, true] {
                        let want = SpectrumError::add_linear(acc, fresh, x, n, shifted, scale, sum, max);
                        let got = SpectrumErrorOf::<ChainUb>::add_linear(acc_c, fresh, x_c, n, shifted, scale, sum, max);
                        let tag = format!("{what}: add_linear scale {scale:e} fresh {fresh} shifted {shifted}");
                        assert_chain_matches(&tag, got, want);
                        for sqr in [false, true] {
                            let want = SpectrumError::mul_add_term(acc, fresh, x, y, n, sqr, shifted, scale, mx, my, sum, max);
                            let got = SpectrumErrorOf::<ChainUb>::mul_add_term(
                                acc_c, fresh, x_c, y_c, n, sqr, shifted, scale, mx, my, sum, max,
                            );
                            assert_chain_matches(&format!("{tag}: mul_add_term sqr {sqr}"), got, want);
                        }
                    }
                }
            }
        }
    }
    let (k, f) = CHAIN_WORST.with(|w| w.get());
    assert!(k >= 1 && f >= 1, "no chain reached finish");
    println!("spectrum error chains: deepest {k} of {CHAIN_DEPTH} roundings, {f} of {CHAIN_UNDERFLOWS} underflows");
}

#[test]
fn test_twist_roots_within_beta_w_and_bit_identical() {
    let limit = BETA_W as f64 / 65_536.0 * U;
    let mut worst = 0.0f64;
    let sizes: Vec<usize> = if RELEASE {
        test_sizes(1 << 12, 0)
    } else {
        vec![1, 2, 3, 5, 7, 8, 9, 12, 15, 20, 21, 27, 45, 64, 192, 320, 512, 1024]
    };
    for &n in &sizes {
        for d in [1usize % n, (n / 3).max(1) % n, n.saturating_sub(1)] {
            if d == 0 {
                continue;
            }
            for scale in [1.0f64, -2.5] {
                let s = Dd { hi: scale, lo: 0.0 };
                for twist_run in [16usize, 256, 1024] {
                    each_backend(|_, on| {
                        for (slot, &w) in twist_factors_for_test(n, d, scale, twist_run).iter().enumerate() {
                            let e = ((d as u128 * frequency(n, slot) as u128) % n as u128) as usize;
                            let (sin_fx, cos_fx) = fx_sin_cos(e, n);
                            let (re_hi, im_hi) = (fx_to_f64(cos_fx), fx_to_f64(-sin_fx));
                            let ex_dd = DdC {
                                re: Dd { hi: re_hi, lo: fx_to_f64(cos_fx - fx_of(re_hi)) }.mul_on::<f64>(s),
                                im: Dd { hi: im_hi, lo: fx_to_f64(-sin_fx - fx_of(im_hi)) }.mul_on::<f64>(s),
                            };
                            let err = dc_dist(w, ex_dd) / (scale.abs() * limit);
                            assert!(err <= 1.0, "twist root n={n}, d={d}, slot={slot}, run={twist_run}, {on}: {err}");
                            worst = worst.max(err);
                        }
                    });
                }
            }
        }
    }
    println!("spectrum twist roots: worst {worst:.4} of BETA_W");
}

// `x * 2^e`, rounded once (to the subnormal grid if it lands there; `x` finite).
fn ldexp(x: f64, e: i32) -> f64 {
    if x == 0.0 || !x.is_finite() {
        return x;
    }
    let (mut m, mut e) = (x, e);
    while m.abs() >= 2.0 {
        m *= 0.5;
        e += 1;
    }
    while m.abs() < 1.0 {
        m *= 2.0;
        e -= 1;
    }
    let pow2 = |k: i32| f64::from_bits(((1023 + k) as u64) << 52);
    if e > 1023 {
        m.signum() * f64::INFINITY
    } else if e >= -1022 {
        m * pow2(e)
    } else if e >= -1022 - 60 {
        (m * pow2(-1022)) * pow2(e + 1022)
    } else {
        0.0 * m
    }
}

// `2^k` exactly (`f64::powi` rounds through `1 / 2^-k` past `2^-1023` in debug builds).
fn p2(k: i32) -> f64 {
    ldexp(1.0, k)
}

// `(m, e)` with `x = m * 2^e` exactly and `1 <= |m| < 2` (`x` finite, nonzero).
fn frexp(x: f64) -> (f64, i32) {
    let (mut m, mut e) = (x, 0);
    while m.abs() >= 2.0 {
        m *= 0.5;
        e += 1;
    }
    while m.abs() < 1.0 {
        m *= 2.0;
        e -= 1;
    }
    (m, e)
}

fn ldexp_ddc(z: DdC, e: i32) -> DdC {
    DdC { re: Dd { hi: ldexp(z.re.hi, e), lo: ldexp(z.re.lo, e) }, im: Dd { hi: ldexp(z.im.hi, e), lo: ldexp(z.im.lo, e) } }
}

#[test]
fn test_twist_roots_post_scaled_within_bound() {
    // Scales outside `is_prescaled` multiply the unit-modulus twist after rounding (`SHIFT_POST_*`).
    // `w = fl(fl(t * base) * s)`: twist error `BETA_W`, then one rounding `u` (`SHIFT_POST_FRESH - GAMMA`).
    let limit = (crate::bound::SHIFT_POST_FRESH - GAMMA) as f64 / 65_536.0 * U;
    let mut worst = 0.0f64;
    for &n in &[2usize, 8, 12, 64, 192, 320] {
        for d in [1usize, n / 3 + 1, n - 1] {
            if d % n == 0 {
                continue;
            }
            let scales =
                [f64::from_bits(1), f64::from_bits(7), 1.5 * p2(-1030), p2(-700), -1.25 * p2(-501), 1.75 * p2(600), 1.75 * p2(1022)];
            for scale in scales {
                let (ms, es) = frexp(scale);
                for twist_run in [16usize, 256] {
                    each_backend(|_, on| {
                        for (slot, &w) in twist_factors_for_test(n, d, scale, twist_run).iter().enumerate() {
                            let e = ((d as u128 * frequency(n, slot) as u128) % n as u128) as usize;
                            let (sin_fx, cos_fx) = fx_sin_cos(e, n);
                            let (re_hi, im_hi) = (fx_to_f64(cos_fx), fx_to_f64(-sin_fx));
                            let s = Dd { hi: ms, lo: 0.0 };
                            let ex_dd = ldexp_ddc(
                                DdC {
                                    re: Dd { hi: re_hi, lo: fx_to_f64(cos_fx - fx_of(re_hi)) }.mul_on::<f64>(s),
                                    im: Dd { hi: im_hi, lo: fx_to_f64(-sin_fx - fx_of(im_hi)) }.mul_on::<f64>(s),
                                },
                                es,
                            );
                            let bound = scale.abs() * limit * SLACK + f64::from_bits(2);
                            let err = dc_dist(w, ex_dd);
                            assert!(
                                err <= bound,
                                "post-scaled twist n={n}, d={d}, scale={scale:e}, slot={slot}, run={twist_run}, {on}: {err:e} > {bound:e}"
                            );
                            worst = worst.max(err / bound);
                        }
                    });
                }
            }
        }
    }
    println!("spectrum post-scaled twist roots: worst {worst:.4} of bound");
}

// Asserts `out` is within `s.error_bound()` of `want` (or that `s` is poisoned).
fn check_spectrum_vs(plan: &SpectrumPlan<'_>, s: crate::Spectrum<'_>, want: &[DdC], tag: &str) -> f64 {
    let bound = s.error_bound();
    let mut out = vec![Complex::ZERO; want.len()];
    plan.invert(s, &mut out);
    if !bound.is_finite() {
        return 0.0;
    }
    let nan_max = |m: f64, e: f64| if e.is_nan() || m.is_nan() { f64::NAN } else { m.max(e) };
    let err = out.iter().zip(want).map(|(&g, &w)| dc_dist(g, w)).fold(0.0, nan_max);
    assert!(err <= bound * SLACK + f64::from_bits(2), "{tag}: err {err:e} > bound {bound:e}");
    if bound > 0.0 { err / bound } else { 0.0 }
}

#[test]
fn test_spectrum_extreme_scale_n1_counterexamples() {
    let t = Tuning::default();
    let p1 = SpectrumPlan::new(Shape::Span { len: 1 }, &t).unwrap();
    let w = p1.spectrum_len();
    let c = |re: f64| Complex::new(re, 0.0);
    let want = |re: f64| [DdC { re: Dd { hi: re, lo: 0.0 }, im: Dd::ZERO }];
    each_backend(|_, on| {
        let (mut b0, mut b1, mut b2) = (vec![Complex::ZERO; w], vec![Complex::ZERO; w], vec![Complex::ZERO; w]);
        // COR-C2: `3 * 2^-550 * 2^-530` underflows to 0, and `2^1500` scales the lost value to `3 * 2^420`.
        // `check_spectrum_vs` skips a non-finite bound, so every case that must stay certified asserts a finite one.
        let finite = |s: &crate::Spectrum<'_>, tag: &str| {
            assert!(s.error_bound().is_finite(), "{tag}: bound {:e} should be finite", s.error_bound());
        };
        let mut s = p1.forward(&[c(3.0 * p2(-550))], &mut b0);
        s.scale(p2(-530));
        s.scale(p2(1000));
        // Mid-chain the bound is finite (about 1) and must cover the lost `3 * 2^-80`.
        let mut mid = p1.zeroed(&mut b1);
        mid.copy_from(&s);
        let tag = format!("COR-C2 scale chain at 2^470, {on}");
        finite(&mid, &tag);
        check_spectrum_vs(&p1, mid, &want(3.0 * p2(-80)), &tag);
        // The last `2^500` lifts the bound past the overflow ceiling: it may only poison, never certify 0.
        s.scale(p2(500));
        check_spectrum_vs(&p1, s, &want(3.0 * p2(420)), &format!("COR-C2 scale chain, {on}"));

        // COR-C2 through `add_linear`'s unshifted power-of-two arms, fresh and accumulating.
        for fresh in [true, false] {
            let x = p1.forward(&[c(3.0 * p2(-550))], &mut b0);
            let mut acc = if fresh { p1.zeroed(&mut b1) } else { p1.forward(&[c(p2(-1000))], &mut b1) };
            acc.add_shifted(&x, 0, p2(-530), Sign::Plus);
            acc.scale(p2(1000));
            acc.scale(p2(60));
            let base = if fresh { 0.0 } else { p2(60) };
            let want = [DdC { re: Dd { hi: base, lo: 0.0 }.add(Dd { hi: 3.0 * p2(-20), lo: 0.0 }), im: Dd::ZERO }];
            let tag = format!("COR-C2 add_shifted fresh={fresh}, {on}");
            finite(&acc, &tag);
            check_spectrum_vs(&p1, acc, &want, &tag);
        }

        // COR-C3: `x * y = 2^-1076` underflows before the scale `2^1000` lifts it to `2^-76`.
        let v = p2(-538);
        for sqr in [false, true] {
            let sx = p1.forward(&[c(v)], &mut b0);
            let sy = p1.forward(&[c(v)], &mut b1);
            let mut acc = p1.zeroed(&mut b2);
            if sqr {
                acc.sqr_add_shifted(&sx, 0, p2(1000), Sign::Plus);
            } else {
                acc.mul_add_shifted(&sx, &sy, 0, p2(1000), Sign::Plus);
            }
            let tag = format!("COR-C3 sqr={sqr}, {on}");
            finite(&acc, &tag);
            check_spectrum_vs(&p1, acc, &want(p2(-76)), &tag);
        }
    });
}

#[derive(Clone, Copy, Debug)]
enum ShiftOp {
    Add,
    Mul,
    Sqr,
}

#[test]
fn test_shifted_extreme_scales_against_dd_reference() {
    let mut rng = StdRng::seed_from_u64(0xC4);
    let mut shapes: Vec<Shape> = vec![Shape::Cyclic { n: 8 }, Shape::Cyclic { n: 192 }];
    for n in [2usize, 4, 8, 12, 16, 64] {
        shapes.push(Shape::Span { len: n });
        shapes.push(Shape::Linear { a: n / 2, b: n - n / 2 + 1 });
    }
    let scales = [
        f64::from_bits(1),
        f64::from_bits(5),
        p2(-1060),
        1.5 * p2(-1022),
        1.25 * p2(-800),
        1.5 * p2(-501),
        p2(-500),
        -0.75,
        1.0,
        3.0 * p2(499),
        p2(500),
        -1.5 * p2(501),
        1.3 * p2(700),
        p2(1000),
        f64::MAX,
    ];
    // Input exponents `(e_x, e_y)`: tiny operands underflow in `cmul` before a huge scale lifts them.
    let exps = [(-1000i32, -538i32), (-538, -538), (-300, 0), (0, 0), (200, 150)];
    let (mut worst, mut checked, mut poisoned) = (0.0f64, 0usize, 0usize);
    for &shape in &shapes {
        let plan = SpectrumPlan::new(shape, &Tuning::default()).unwrap();
        let (len, cyclic) = match shape {
            Shape::Cyclic { n } => (n, true),
            _ => (plan.len(), false),
        };
        let size = SpectrumPlan::cyclic_len(len).unwrap();
        let (lx, ly) = if cyclic { (len, len / 2 + 1) } else { ((len / 3).max(1), (len / 4).max(1)) };
        let mant = |rng: &mut StdRng, k: usize| -> Vec<Complex> {
            let mut m = || if rng.gen() { rng.gen_range(0.5..1.0) } else { -rng.gen_range(0.5..1.0) };
            (0..k).map(|_| Complex::new(m(), m())).collect()
        };
        let (xm, ym) = (mant(&mut rng, lx), mant(&mut rng, ly));
        let (xd, yd): (Vec<DdC>, Vec<DdC>) = (xm.iter().map(|&z| ddc(z)).collect(), ym.iter().map(|&z| ddc(z)).collect());
        let mut tx = vec![DDC_ZERO; size];
        tx[..lx].copy_from_slice(&xd);
        let (txy, txx) = (dd_conv(&xd, &yd, Some(size)), dd_conv(&xd, &xd, Some(size)));
        let mut shifts: Vec<usize> = if cyclic { vec![1, size - 1, size / 3 + 1, 2 * size + 5] } else { vec![1, 2, 3] };
        shifts.retain(|&s| s % size != 0);
        for &(ex, ey) in &exps {
            let x: Vec<Complex> = xm.iter().map(|z| Complex::new(ldexp(z.re, ex), ldexp(z.im, ex))).collect();
            let y: Vec<Complex> = ym.iter().map(|z| Complex::new(ldexp(z.re, ey), ldexp(z.im, ey))).collect();
            for op in [ShiftOp::Add, ShiftOp::Mul, ShiftOp::Sqr] {
                let (term, e_in, reach) = match op {
                    ShiftOp::Add => (&tx, ex, lx),
                    ShiftOp::Mul => (&txy, ex + ey, lx + ly - 1),
                    ShiftOp::Sqr => (&txx, 2 * ex, 2 * lx - 1),
                };
                for &shift in &shifts {
                    if !cyclic && reach + shift > len {
                        continue;
                    }
                    for &scale in &scales {
                        // Two terms: fresh `+scale * T` at `shift`, then accumulated `-scale2 * T` at `shift2`.
                        let scale2 = scale * 0.375;
                        let shift2 = if cyclic { shift + 1 } else { shift - 1 };
                        let mut want = vec![DDC_ZERO; size];
                        for (s, sh, sign) in [(scale, shift, 1.0), (scale2, shift2, -1.0)] {
                            if s == 0.0 || (sh % size == 0 && sh != 0) {
                                continue;
                            }
                            let (ms, es) = frexp(s * sign);
                            let m = DdC { re: Dd { hi: ms, lo: 0.0 }, im: Dd::ZERO };
                            for (k, &v) in term.iter().enumerate() {
                                let slot = (k + sh) % size;
                                want[slot] = dc_add(want[slot], ldexp_ddc(v.mul(m), es + e_in));
                            }
                        }
                        let want = &want[..len];
                        each_backend(|_, on| {
                            for twist_run in [16usize, 256] {
                                let plan = SpectrumPlan::new(shape, &Tuning::default().with_twist_run(twist_run)).unwrap();
                                let w = plan.spectrum_len();
                                let mut store = vec![Complex::ZERO; 3 * w];
                                let (s0, rest) = store.split_at_mut(w);
                                let (s1, s2) = rest.split_at_mut(w);
                                let (sx, sy) = (plan.forward(&x, s0), plan.forward(&y, s1));
                                let mut acc = plan.zeroed(s2);
                                let tag =
                                    format!("{shape:?} {op:?} e=({ex},{ey}) shift={shift} scale={scale:e} run={twist_run} {on}");
                                for (s, sh, sign) in [(scale, shift, Sign::Plus), (scale2, shift2, Sign::Minus)] {
                                    if sh % size == 0 && sh != 0 {
                                        continue;
                                    }
                                    match op {
                                        ShiftOp::Add => acc.add_shifted(&sx, sh, s, sign),
                                        ShiftOp::Mul => acc.mul_add_shifted(&sx, &sy, sh, s, sign),
                                        ShiftOp::Sqr => acc.sqr_add_shifted(&sx, sh, s, sign),
                                    }
                                }
                                if acc.error_bound().is_finite() {
                                    checked += 1;
                                } else {
                                    poisoned += 1;
                                }
                                worst = worst.max(check_spectrum_vs(&plan, acc, want, &tag));
                            }
                        });
                    }
                }
            }
        }
    }
    assert!(checked > 1000, "too few finite-bound cases checked ({checked}, {poisoned} poisoned)");
    println!("shifted extreme scales: worst {worst:.4} of bound over {checked} cases ({poisoned} poisoned)");
}

fn dd_conv(a: &[DdC], b: &[DdC], cyclic: Option<usize>) -> Vec<DdC> {
    conv_by(a, b, cyclic, DDC_ZERO, |acc, x, y| *acc = dc_add(*acc, x.mul(y)))
}

#[test]
fn test_spectrum_error_bounds_hold_against_dd_reference() {
    let mut rng = StdRng::seed_from_u64(91);
    let (mut worst_batch, mut worst_chain, mut worst_cancel, mut worst_cyc) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let sizes: &[usize] = if RELEASE { &[3, 5, 7, 12, 20, 27, 45, 64, 96, 150, 256, 320] } else { &[3, 5, 12, 27, 45, 64, 150] };
    let check_bound = |out: &[Complex], want: &[DdC], bnd: f64, worst: &mut f64, tag: &str| {
        let max_err = out.iter().zip(want).map(|(&g, &w)| dc_dist(g, w)).fold(0.0, f64::max);
        assert!(max_err <= bnd, "{tag}: err {max_err:e} > bound {bnd:e}");
        if bnd > 0.0 {
            *worst = (*worst).max(max_err / bnd);
        }
    };

    for &span in sizes {
        let (la, lb) = ((span / 3).max(1), (span / 4).max(1));
        let x: Vec<Complex> = (0..la).map(|_| Complex::new(rng.gen_range(-50.0..50.0), rng.gen_range(-50.0..50.0))).collect();
        let y: Vec<Complex> = (0..lb).map(|_| Complex::new(rng.gen_range(-50.0..50.0), rng.gen_range(-50.0..50.0))).collect();
        let (xd, yd): (Vec<DdC>, Vec<DdC>) = (x.iter().map(|&c| ddc(c)).collect(), y.iter().map(|&c| ddc(c)).collect());
        let xy = dd_conv(&xd, &yd, None);
        let shift = span.saturating_sub(2 * lb).min(span / 3);
        let sh_x = usize::from(la < span);

        // Batch: `x*y - 2.5 * shift(y^2, shift) + 3.0 * shift(x, sh_x)`.
        let mut want = vec![DDC_ZERO; span];
        for (k, &c) in xy.iter().enumerate() {
            if k < span { want[k] = dc_add(want[k], c); }
        }
        let s25 = DdC { re: Dd { hi: -2.5, lo: 0.0 }, im: Dd::ZERO };
        for (k, c) in dd_conv(&yd, &yd, None).into_iter().enumerate() {
            if k + shift < span { want[k + shift] = dc_add(want[k + shift], c.mul(s25)); }
        }
        let s3 = DdC { re: Dd { hi: 3.0, lo: 0.0 }, im: Dd::ZERO };
        for (k, &c) in xd.iter().enumerate() {
            if k + sh_x < span { want[k + sh_x] = dc_add(want[k + sh_x], c.mul(s3)); }
        }
        each_backend(|_, _| {
            for twist_run in [16usize, 256] {
                let plan = SpectrumPlan::new(Shape::Span { len: span }, &Tuning::default().with_twist_run(twist_run)).unwrap();
                let w = plan.spectrum_len();
                let mut store = vec![Complex::ZERO; 3 * w];
                let (s0, rest) = store.split_at_mut(w);
                let (s1, s2) = rest.split_at_mut(w);
                let (sx, sy) = (plan.forward(&x, s0), plan.forward(&y, s1));
                let mut sum = plan.zeroed(s2);
                sum.mul_add(&sx, &sy);
                sum.sqr_add_shifted(&sy, shift, 2.5, Sign::Minus);
                sum.add_shifted(&sx, sh_x, 3.0, Sign::Plus);
                let bnd = sum.error_bound();
                let mut out = vec![Complex::ZERO; span];
                plan.invert(sum, &mut out);
                check_bound(&out, &want, bnd, &mut worst_batch, &format!("batch span={span}"));
            }
        });

        // Degree-4 chain: `(x * y)^2`.
        let want_chain = dd_conv(&xy, &xy, None);
        let chain_len = want_chain.len();
        each_backend(|_, _| {
            let plan = SpectrumPlan::new(Shape::Span { len: chain_len }, &Tuning::default()).unwrap();
            let w = plan.spectrum_len();
            let (mut a, mut b_buf) = (vec![Complex::ZERO; w], vec![Complex::ZERO; w]);
            let mut s = plan.forward(&x, &mut a);
            s.mul_assign(&plan.forward(&y, &mut b_buf));
            s.square();
            let bnd = s.error_bound();
            let mut out = vec![Complex::ZERO; chain_len];
            plan.invert(s, &mut out);
            check_bound(&out, &want_chain, bnd, &mut worst_chain, &format!("chain len={chain_len}"));
        });

        // Heavy cancellation: `((x * y) - (x * y_pert)) * y`.
        let mut y_pert = y.clone();
        y_pert[0].re += 1e-6;
        let ypd: Vec<DdC> = y_pert.iter().map(|&c| ddc(c)).collect();
        let diff_xy: Vec<DdC> = xy.iter().zip(dd_conv(&xd, &ypd, None)).map(|(&a, b)| dc_sub(a, b)).collect();
        let want_cancel = dd_conv(&diff_xy, &yd, None);
        let c_len = want_cancel.len();
        each_backend(|_, _| {
            let plan = SpectrumPlan::new(Shape::Span { len: c_len }, &Tuning::default()).unwrap();
            let w = plan.spectrum_len();
            let mut store = vec![Complex::ZERO; 4 * w];
            let mut p = store.chunks_exact_mut(w);
            let (sx, sy, syp) = (plan.forward(&x, p.next().unwrap()), plan.forward(&y, p.next().unwrap()), plan.forward(&y_pert, p.next().unwrap()));
            let mut acc = plan.zeroed(p.next().unwrap());
            acc.mul_add(&sx, &sy);
            acc.mul_sub(&sx, &syp);
            acc.mul_assign(&sy);
            let bnd = acc.error_bound();
            let mut out = vec![Complex::ZERO; c_len];
            plan.invert(acc, &mut out);
            check_bound(&out, &want_cancel, bnd, &mut worst_cancel, &format!("cancel len={c_len}"));
        });

        // Cyclic wraparound + correlation (`mul_conj_add`).
        let n = SpectrumPlan::cyclic_len(span).unwrap();
        let mut want_cyc = dd_conv(&xd, &yd, Some(n));
        for (i, &xi) in xd.iter().enumerate() {
            for (j, &yj) in yd.iter().enumerate() {
                let k = (i + n - (j % n)) % n;
                want_cyc[k] = dc_add(want_cyc[k], xi.mul(dc_conj(yj)));
            }
        }
        each_backend(|_, _| {
            let plan = SpectrumPlan::new(Shape::Cyclic { n }, &Tuning::default()).unwrap();
            let w = plan.spectrum_len();
            let mut store = vec![Complex::ZERO; 3 * w];
            let (s0, rest) = store.split_at_mut(w);
            let (s1, s2) = rest.split_at_mut(w);
            let (sx, sy) = (plan.forward(&x, s0), plan.forward(&y, s1));
            let mut acc = plan.zeroed(s2);
            acc.mul_add(&sx, &sy);
            acc.mul_conj_add(&sx, &sy);
            let bnd = acc.error_bound();
            let mut out = vec![Complex::ZERO; n];
            plan.invert(acc, &mut out);
            check_bound(&out, &want_cyc, bnd, &mut worst_cyc, &format!("cyclic n={n}"));
        });
    }
    println!(
        "spectrum bounds: batch {worst_batch:.4}, chain {worst_chain:.4}, cancel {worst_cancel:.4}, cyclic {worst_cyc:.4}"
    );
}

#[test]
fn test_spectrum_exact_guaranteed_and_checked() {
    let t = Tuning::default();
    let mut rng = StdRng::seed_from_u64(97);

    // 1. Guaranteed exact (B < 0.5): integer real (`invert_i64`) & Gaussian integer (`invert_exact`).
    {
        let (la, lb, shift) = (180usize, 110usize, 13usize);
        let a: Vec<i64> = (0..la).map(|_| rng.gen_range(-32_768..=32_767)).collect();
        let b: Vec<i64> = (0..lb).map(|_| rng.gen_range(-32_768..=32_767)).collect();
        let span = (la + lb - 1).max(2 * lb - 1 + shift);
        let mut want = vec![0i128; span];
        for (i, &x) in a.iter().enumerate() {
            want[i + 5] += 7 * x as i128;
            for (j, &y) in b.iter().enumerate() {
                want[i + j] += x as i128 * y as i128;
            }
        }
        for (i, &x) in b.iter().enumerate() {
            for (j, &y) in b.iter().enumerate() {
                want[i + j + shift] -= 3 * (x as i128 * y as i128);
            }
        }
        let want_i64: Vec<i64> = want.into_iter().map(|v| i64::try_from(v).unwrap()).collect();

        let ga: Vec<Complex> = a.iter().enumerate().map(|(i, &v)| Complex::new(v as f64, (i as i64 - 50) as f64)).collect();
        let gb: Vec<Complex> = b.iter().enumerate().map(|(i, &v)| Complex::new(v as f64, (20 - i as i64) as f64)).collect();
        let want_g = conv_by(&ga, &gb, None, (0i128, 0i128), |acc, x, y| {
            let (xr, xi, yr, yi) = (x.re as i128, x.im as i128, y.re as i128, y.im as i128);
            acc.0 += xr * yr - xi * yi;
            acc.1 += xr * yi + xi * yr;
        });

        each_backend(|_, _| {
            let plan = SpectrumPlan::new(Shape::Span { len: span }, &t).unwrap();
            let w = plan.spectrum_len();
            let (mut s0, mut s1, mut s2) = (vec![Complex::ZERO; w], vec![Complex::ZERO; w], vec![Complex::ZERO; w]);
            let (sa, sb) = (plan.forward_i64(&a, &mut s0), plan.forward_i64(&b, &mut s1));
            let mut acc = plan.zeroed(&mut s2);
            acc.mul_add(&sa, &sb);
            acc.sqr_add_shifted(&sb, shift, 3.0, Sign::Minus);
            acc.add_shifted(&sa, 5, 7.0, Sign::Plus);
            assert!(acc.is_exact_int() && acc.is_exact_real() && acc.error_bound() < 0.5);
            let mut out = vec![0i64; span];
            plan.invert_i64(acc, &mut out).unwrap();
            assert_eq!(out, want_i64);

            let gplan = SpectrumPlan::new(Shape::Linear { a: la, b: lb }, &t).unwrap();
            let gw = gplan.spectrum_len();
            let (mut g0, mut g1, mut copy_buf) = (vec![Complex::ZERO; gw], vec![Complex::ZERO; gw], vec![Complex::ZERO; gw]);
            let mut gs = gplan.forward(&ga, &mut g0);
            gs.mul_assign(&gplan.forward(&gb, &mut g1));
            assert!(gs.is_exact_int() && !gs.is_exact_real() && gs.error_bound() < 0.5);

            let mut bad_i64 = vec![42i64; gplan.len()];
            let mut gs_copy = gplan.zeroed(&mut copy_buf);
            gs_copy.copy_from(&gs);
            assert_eq!(gplan.invert_i64(gs_copy, &mut bad_i64), Err(FftError::UnprovenSpectrum { len: gplan.len() }));
            assert!(bad_i64.iter().all(|&v| v == 42));

            let mut gout = vec![Complex::ZERO; gplan.len()];
            gplan.invert_exact(gs, &mut gout).unwrap();
            for (got, &(wr, wi)) in gout.iter().zip(&want_g) {
                assert_eq!((got.re as i128, got.im as i128), (wr, wi));
            }
        });
    }

    // 2. Checked range (0.5 <= B < 1.0), early rejection (B >= 1.0), and `[2^51, 2^53)` edge cases.
    {
        let n = 256usize;
        let plan = SpectrumPlan::new(Shape::Cyclic { n }, &t).unwrap();
        let mut s_buf = vec![Complex::ZERO; plan.spectrum_len()];
        let base_signs: Vec<i64> = (0..n).map(|_| if rng.gen() { 1 } else { -1 }).collect();

        let big: Vec<i64> = base_signs.iter().map(|&s| s * 900_000).collect();
        each_backend(|_, _| {
            let mut sp = plan.forward_i64(&big, &mut s_buf);
            sp.square();
            assert!(sp.error_bound() >= 1.0, "expected B >= 1.0, got {}", sp.error_bound());
            let mut out = vec![99i64; n];
            assert_eq!(plan.invert_i64(sp, &mut out), Err(FftError::UnprovenSpectrum { len: n }));
            assert!(out.iter().all(|&v| v == 99), "early UnprovenSpectrum wrote to out");
        });

        let (mut proven, mut rejected) = (0usize, 0usize);
        for mag in [560_000i64, 620_000, 680_000, 710_000, 725_000, 730_000] {
            let x: Vec<i64> = base_signs.iter().map(|&s| s * mag).collect();
            let want: Vec<i64> = conv_by(&x, &x, Some(n), 0i128, |acc, u, v| *acc += u as i128 * v as i128)
                .into_iter()
                .map(|v| i64::try_from(v).unwrap())
                .collect();
            each_backend(|_, _| {
                let mut sp = plan.forward_i64(&x, &mut s_buf);
                sp.square();
                let bnd = sp.error_bound();
                if (0.5..1.0).contains(&bnd) {
                    let mut out = vec![0i64; n];
                    match plan.invert_i64(sp, &mut out) {
                        Ok(()) => {
                            assert_eq!(out, want, "checked invert_i64 false positive at mag={mag}, B={bnd}");
                            proven += 1;
                        }
                        Err(FftError::UnprovenSpectrum { len }) => {
                            assert_eq!(len, n);
                            rejected += 1;
                        }
                        Err(other) => panic!("unexpected error: {other:?}"),
                    }
                }
            });
        }
        assert!(proven > 0, "expected at least one checked spectrum proven exact (proven={proven}, rejected={rejected})");

        let small: Vec<i64> = vec![1, 2, 3, 4];
        let mut sp = plan.forward_i64(&small, &mut s_buf);
        sp.scale(1.5);
        assert!(!sp.is_exact_int());
        assert_eq!(plan.invert_i64(sp, &mut vec![0; n]), Err(FftError::UnprovenSpectrum { len: n }));

        let mut sp = plan.forward_i64(&small, &mut s_buf);
        sp.scale(f64::NAN);
        assert!(!sp.error_bound().is_finite());
        assert_eq!(plan.invert_exact(sp, &mut vec![Complex::ZERO; n]), Err(FftError::UnprovenSpectrum { len: n }));

        let sp = plan.forward_i64(&[(1i64 << 53) + 1], &mut s_buf);
        assert!(!sp.is_exact_int());
        assert_eq!(plan.invert_i64(sp, &mut vec![0; n]), Err(FftError::UnprovenSpectrum { len: n }));

        for &(cn, vals) in &[
            (1usize, [((1i64 << 52) + 314_159), 0]),
            (2usize, [((1i64 << 51) + 271_828), -((1i64 << 51) + 141_421)]),
        ] {
            let cplan = SpectrumPlan::new(Shape::Cyclic { n: cn }, &t).unwrap();
            let mut cbuf = vec![Complex::ZERO; cplan.spectrum_len()];
            each_backend(|_, _| {
                let sp = cplan.forward_i64(&vals[..cn], &mut cbuf);
                assert!(sp.error_bound() < 1.0, "cn={cn} bound={}", sp.error_bound());
                let mut out = vec![0i64; cn];
                cplan.invert_i64(sp, &mut out).unwrap();
                assert_eq!(out, &vals[..cn]);
            });
        }
    }
}

// -----------------------------------------------------------------------------
// Limb spectra (`limb.rs`): the accumulator constant and the accumulating recombination
// -----------------------------------------------------------------------------

// `LIMB_K_ACC`, derived on the code: `recombine_acc`'s accumulator add (`cadd`, run here on `Tracked`)
// rounds each component once, of exactly `acc + t`, so it errs by at most `u |acc + t|` a component.
// `bound.rs` ("Limb spectra") turns one such add per term into `2 u Pi_j (1 + 2^-19)`; the committed
// constant is `2 CMADD_ACC (1 + 2^-21)`, twice that, as the design fixes it.
#[test]
fn test_limb_constants_cover_derivation() {
    use crate::bound::LIMB_K_ACC;
    SOURCES.with(|s| s.borrow_mut().clear());
    let input = |i: usize| {
        let mut v = Tracked::ZERO;
        v.lin[i] = Dd::ONE;
        v
    };
    let (acc, term) = ((input(0), input(1)), (input(2), input(3)));
    let sum = cadd::<Tracked>(acc, term);
    let sources = SOURCES.with(|s| s.borrow().clone());
    let mut roundings = 0.0f64;
    for (c, out) in [sum.0, sum.1].iter().enumerate() {
        for (i, d) in out.lin.iter().enumerate() {
            let want = if i == c || i == c + 2 { 1.0 } else { 0.0 };
            assert_eq!((d.hi, d.lo), (want, 0.0), "component {c} is not acc + t");
        }
        let used: Vec<usize> = (0..MAX_SOURCES).filter(|&o| out.err[o] != 0.0).collect();
        assert_eq!(used.len(), 1, "component {c}: {} roundings", used.len());
        let o = used[0];
        assert_eq!(out.err[o].abs(), 1.0);
        assert!(sources[o].lin.iter().zip(&out.lin).all(|(a, b)| *a == b.hi), "component {c} rounds another value");
        roundings = roundings.max(out.err[o].abs());
    }
    let need = 2.0 * roundings * (1.0 + 2f64.powi(-19));
    let got = LIMB_K_ACC as f64 / 65_536.0;
    let committed = 2.0 * (2.0 + U) * (1.0 + 2f64.powi(-21));
    assert!(got >= need && got >= committed, "LIMB_K_ACC {got}u below its derivation {need}u / {committed}u");
    assert!(got < committed + 1e-4, "LIMB_K_ACC {got}u loose against {committed}u");
}

// The accumulating recombination on every backend: fresh, it is the in-place recombination bit for
// bit (so `MU` covers it); accumulating, each component is one IEEE add of that to the accumulator.
#[test]
fn test_accumulating_recombination_is_one_add() {
    use crate::product::recombine_acc;
    let mut rng = StdRng::seed_from_u64(53);
    for m in test_sizes(if RELEASE { 1 << 13 } else { 1 << 9 }, 1) {
        let mut words = vec![0u64; product_table_words(2 * m).unwrap()];
        let lent = ProductLent::build(2 * m, &mut words);
        let roots = exact_roots(&lent.complex, m);
        let points = |rng: &mut StdRng| -> Vec<Complex> {
            (0..m).map(|_| Complex::new(rng.gen_range(-1e6..1e6), rng.gen_range(-1e6..1e6))).collect()
        };
        let (za, zb, acc) = (points(&mut rng), points(&mut rng), points(&mut rng));
        let bits = |z: &[Complex]| z.iter().map(|c| (c.re.to_bits(), c.im.to_bits())).collect::<Vec<_>>();
        each_backend(|_, on| {
            for sqr in [false, true] {
                let mut in_place = za.clone();
                let mut fresh = acc.clone();
                let mut added = acc.clone();
                if sqr {
                    recombine::<true>(&mut in_place, &[], lent.recombine, &roots);
                    recombine_acc::<true, true>(&mut fresh, &za, &[], lent.recombine, &roots);
                    recombine_acc::<true, false>(&mut added, &za, &[], lent.recombine, &roots);
                } else {
                    recombine::<false>(&mut in_place, &zb, lent.recombine, &roots);
                    recombine_acc::<false, true>(&mut fresh, &za, &zb, lent.recombine, &roots);
                    recombine_acc::<false, false>(&mut added, &za, &zb, lent.recombine, &roots);
                }
                assert!(bits(&fresh) == bits(&in_place), "m={m} sqr={sqr} ({on}): a fresh recombination differs");
                let want: Vec<Complex> = acc.iter().zip(&in_place).map(|(a, t)| Complex::new(a.re + t.re, a.im + t.im)).collect();
                assert!(bits(&added) == bits(&want), "m={m} sqr={sqr} ({on}): an accumulation is not one add");
            }
        });
    }
}

// The shifted recombination's scale on every backend: by `s = ±2^rho` alone (`SCALED`) it is the
// unshifted recombination times `s` bit for bit, endpoints included (an exact scale), and a twist
// of `s` at every point (`TWIST` on the run twists of no shift, `cmul` by `(s, 0)`) is that again;
// accumulating, each component is one IEEE add of it. Its odd-digit swap and twists are held to an
// exact oracle in `limb.rs`.
#[test]
fn test_shifted_recombination_scales_exactly() {
    use crate::product::{recombine_acc, recombine_shift};
    let mut rng = StdRng::seed_from_u64(71);
    for m in test_sizes(if RELEASE { 1 << 12 } else { 1 << 8 }, 1) {
        let mut words = vec![0u64; product_table_words(2 * m).unwrap()];
        let lent = ProductLent::build(2 * m, &mut words);
        let roots = exact_roots(&lent.complex, m);
        let points = |rng: &mut StdRng| -> Vec<Complex> {
            (0..m).map(|_| Complex::new(rng.gen_range(-1e6..1e6), rng.gen_range(-1e6..1e6))).collect()
        };
        let (za, zb, acc) = (points(&mut rng), points(&mut rng), points(&mut rng));
        let bits = |z: &[Complex]| z.iter().map(|c| (c.re.to_bits(), c.im.to_bits())).collect::<Vec<_>>();
        let s = if m % 3 == 0 { -8.0 } else { 32_768.0 };
        each_backend(|_, on| {
            let mut slot = core::mem::MaybeUninit::uninit();
            let tau = RunTwists::init(&mut slot, m, 0, s, 16 << (m % 4));
            let mut plain = acc.clone();
            recombine_acc::<false, true>(&mut plain, &za, &zb, lent.recombine, &roots);
            let want: Vec<Complex> = plain.iter().map(|p| Complex::new(p.re * s, p.im * s)).collect();
            let summed: Vec<Complex> = acc.iter().zip(&want).map(|(a, t)| Complex::new(a.re + t.re, a.im + t.im)).collect();
            let (mut scaled, mut twisted) = (acc.clone(), acc.clone());
            recombine_shift::<false, true, false, true, false>(&mut scaled, &za, &zb, lent.recombine, &roots, None, (s, s));
            recombine_shift::<false, true, false, false, true>(&mut twisted, &za, &zb, lent.recombine, &roots, Some(&mut *tau), (s, s));
            assert!(bits(&scaled) == bits(&want), "m={m} ({on}): a scaled recombination is not the scale of it");
            assert!(bits(&twisted) == bits(&want), "m={m} ({on}): a twist by the scale is not the scale");
            let mut added = acc.clone();
            recombine_shift::<false, false, false, true, false>(&mut added, &za, &zb, lent.recombine, &roots, None, (s, s));
            assert!(bits(&added) == bits(&summed), "m={m} ({on}): a scaled accumulation is not one add");
            let (mut sq, mut sq_scaled) = (acc.clone(), acc.clone());
            recombine_acc::<true, true>(&mut sq, &za, &[], lent.recombine, &roots);
            recombine_shift::<true, true, false, false, true>(&mut sq_scaled, &za, &[], lent.recombine, &roots, Some(tau), (s, s));
            let want: Vec<Complex> = sq.iter().map(|p| Complex::new(p.re * s, p.im * s)).collect();
            assert!(bits(&sq_scaled) == bits(&want), "m={m} ({on}): a twisted square by the scale is not the scale");
        });
    }
}

// An output half's rounding error (its two components' 2-norm) in units of `u` relative to the 2-norm
// of the inputs it is linear in, from its `Tracked` sources grouped by depth as the cores' are
// (`core_constants`), or as one group, whichever is less.
fn half_rounding(out: Tc) -> f64 {
    let sources = SOURCES.with(|s| s.borrow().clone());
    let used: Vec<usize> = (0..sources.len()).filter(|&o| out.0.err[o] != 0.0 || out.1.err[o] != 0.0).collect();
    let group = |members: &[usize]| -> f64 {
        if members.is_empty() {
            return 0.0;
        }
        let gt: Vec<Vec<f64>> = members.iter().map(|&o| vec![out.0.err[o], out.1.err[o]]).collect();
        let rows: Vec<Vec<f64>> = members.iter().map(|&o| sources[o].lin.to_vec()).collect();
        let e2 = members.iter().map(|&o| sources[o].e2 * sources[o].e2).sum::<f64>().sqrt();
        spectral_upper(&gt) * (spectral_upper(&rows) + e2 * SLACK) * SLACK
    };
    let max_depth = used.iter().map(|&o| sources[o].depth).max().unwrap_or(0);
    let by_depth: f64 =
        (0..=max_depth).map(|d| group(&used.iter().copied().filter(|&o| sources[o].depth == d).collect::<Vec<_>>())).sum();
    by_depth.min(group(&used)) * SLACK
}

// `LIMB_MU_EVEN` and `LIMB_MU_ODD` (`bound.rs`, "Limb spectra"), derived on `shift_halves` itself
// (`Tracked`) under every flag combination a kernel runs (`(ODD, SCALED, TWIST)`: none, a scale, a
// twist, one digit, one digit and a scale, one digit and a twist): each output half's rounding
// relative to the half it comes from, at roots all around the circle, plus the error of each root it
// is multiplied by (`BETA_W`: the twist, and an odd digit's pair root `w~`). Each half is checked to
// be the exact shift of the halves (`(w O, E)`, then `tau` or `s`), a scale (of either sign) to round
// nothing, and the endpoints (`shift_endpoints`, every combination) to be exact permutations, signs
// and scales. The constants are analytic (`bound.rs`: first-order sums of `BETA_W` and `GAMMA`, one
// unit more each for the second-order terms) and rest on `GAMMA`, a `cmul`'s bound by any unit root,
// not on this grid's maximum: the grid only confirms them. It holds the octant angles (`|re| = |im|`,
// a multiple of 8 steps); a finer grid of 232 steps offset from them derives the same 6.242705u and
// 12.485410u, so the maximum seen is not an artifact of where it samples.
#[test]
fn test_limb_shift_constants_cover_derivation() {
    use crate::bound::{LIMB_MU_EVEN, LIMB_MU_ODD};
    use crate::product::{shift_endpoints, shift_halves};
    let bw = BETA_W as f64 / 65_536.0;
    let input = |i: usize| {
        let mut v = Tracked::ZERO;
        v.lin[i] = Dd::ONE;
        v
    };
    let root = |turn: f64| {
        let (sin, cos) = (turn * core::f64::consts::TAU).sin_cos();
        (Tracked::splat(cos), Tracked::splat(sin))
    };
    // `(re, im)` of a half as complex coefficients on the inputs `(E, O)` (inputs 0, 1 and 2, 3).
    let coefs = |h: Tc| -> [(f64, f64); 2] {
        let at = |i: usize| (h.0.lin[2 * i].hi, h.1.lin[2 * i].hi);
        for i in 0..2 {
            let (a, b) = ((h.0.lin[2 * i + 1].hi, h.1.lin[2 * i + 1].hi), at(i));
            assert!((a.0 + b.1).abs() < 1e-12 && (a.1 - b.0).abs() < 1e-12, "a shifted half is not complex-linear");
        }
        [at(0), at(1)]
    };
    let close = |got: [(f64, f64); 2], want: [(f64, f64); 2], what: &str| {
        for (g, w) in got.iter().zip(&want) {
            assert!((g.0 - w.0).abs() < 1e-12 && (g.1 - w.1).abs() < 1e-12, "{what}: {got:?} for {want:?}");
        }
    };
    let cmul = |a: (f64, f64), b: (f64, f64)| (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0);
    let (mut even, mut odd) = (0.0f64, 0.0f64);
    let steps = if RELEASE { 48 } else { 16 };
    let turns: Vec<f64> = (0..steps).map(|i| i as f64 / steps as f64).chain([0.125 + 1e-3, 0.3711, 0.6180]).collect();
    for &tw in &turns {
        for &ww in &turns {
            let (t, w) = (root(tw), root(ww));
            let (tv, wv) = ((t.0.konst.unwrap(), t.1.konst.unwrap()), (w.0.konst.unwrap(), w.1.konst.unwrap()));
            for s in [1.0, -32_768.0] {
                macro_rules! shifted {
                    ($odd:literal, $scaled:literal, $twist:literal) => {{
                        SOURCES.with(|src| src.borrow_mut().clear());
                        let halves = ((input(0), input(1)), (input(2), input(3)));
                        let (ec, oc) = shift_halves::<Tracked, $odd, $scaled, $twist>(halves, w, t, Tracked::splat(s));
                        // The exact shift: `(E, O)`, or `(w O, E)`, times `tau` or `s` (`tau` carries `s`
                        // in the kernels; here it is a unit root).
                        let (one, zero) = ((1.0, 0.0), (0.0, 0.0));
                        let (mut we, mut wo) = if $odd { ([zero, wv], [one, zero]) } else { ([one, zero], [zero, one]) };
                        let k = if $twist { tv } else if $scaled { (s, 0.0) } else { one };
                        we = we.map(|c| cmul(c, k));
                        wo = wo.map(|c| cmul(c, k));
                        let what = format!("(odd {}, scaled {}, twist {}) at {tw}, {ww}, s {s}", $odd, $scaled, $twist);
                        close(coefs(ec), we, &what);
                        close(coefs(oc), wo, &what);
                        // Roots each half is multiplied by: the twist, and (odd) `w~` on the even half.
                        let roots = |moved: bool| f64::from(u8::from($twist) + u8::from($odd && moved));
                        let scale = if $scaled { s.abs() } else { 1.0 };
                        let (re, ro) = (half_rounding(ec) / scale, half_rounding(oc) / scale);
                        if !$twist && !$odd {
                            assert_eq!(SOURCES.with(|src| src.borrow().len()), 0, "{what}: an unshifted or scaled half rounds");
                        }
                        if $odd && !$twist {
                            assert_eq!(ro, 0.0, "{what}: an odd digit's moved half rounds");
                        }
                        (re + bw * roots(true), ro + bw * roots(false))
                    }};
                }
                let _ = shifted!(false, false, false);
                let _ = shifted!(false, true, false);
                let (e, o) = shifted!(false, false, true);
                even = even.max(e).max(o);
                for (e, o) in [shifted!(true, false, false), shifted!(true, true, false), shifted!(true, false, true)] {
                    odd = odd.max(e).max(o);
                }
            }
        }
    }
    // The endpoints: slot 0 to `(Oc, Ec)` and slot 1 to `(-Oc, Ec)` for one digit, both times `s` and
    // `s1` for a twist or scale, with no rounding.
    for (s, s1) in [(1.0, 1.0), (1.0, -1.0), (-32_768.0, 32_768.0), (2.0, 2.0)] {
        macro_rules! ends {
            ($odd:literal, $scale:literal) => {{
                SOURCES.with(|src| src.borrow_mut().clear());
                let (e0, e1) = shift_endpoints::<Tracked, $odd, $scale>(((input(0), input(1)), (input(2), input(3))), (Tracked::splat(s), Tracked::splat(s1)));
                assert_eq!(SOURCES.with(|src| src.borrow().len()), 0, "endpoints (odd {}, scale {}) round", $odd, $scale);
                let (k0, k1) = if $scale { (s, s1) } else { (1.0, 1.0) };
                let want: [(usize, f64); 4] = if $odd { [(1, k0), (0, k0), (3, -k1), (2, k1)] } else { [(0, k0), (1, k0), (2, k1), (3, k1)] };
                for (out, (from, k)) in [e0.0, e0.1, e1.0, e1.1].iter().zip(want) {
                    for i in 0..4 {
                        let c = if i == from { k } else { 0.0 };
                        assert_eq!((out.lin[i].hi, out.lin[i].lo), (c, 0.0), "endpoints (odd {}, scale {}), s {s}, s1 {s1}", $odd, $scale);
                    }
                }
            }};
        }
        ends!(false, false);
        ends!(false, true);
        ends!(true, false);
        ends!(true, true);
    }
    for (name, committed, need) in [("LIMB_MU_EVEN", LIMB_MU_EVEN, even), ("LIMB_MU_ODD", LIMB_MU_ODD, odd)] {
        let got = (committed - MU) as f64 / 65_536.0;
        assert!(got >= need, "{name}: {got}u past MU below its derivation {need}u");
        assert!(got < need + 1e-3, "{name}: {got}u past MU loose against {need}u");
    }
    println!("limb shift constants: even {even:.6}u, odd {odd:.6}u past MU");
}

// The shifted recombination (`recombine_shift`, `limb::Spectrum::mul_add_shifted`'s kernel) against a
// double-double reference, as `test_recombination_stays_within_mu` holds the plain one: every flag
// combination (one digit, twists, scales of both signs, squares) and its endpoints, on every backend,
// within `8 mu |s| |Za| |Zb|` summed over the points, `mu` the kernel's constant (`MU`, `LIMB_MU_EVEN`
// or `LIMB_MU_ODD`). What that argument rests on is held too, output by output: each output `4 Zc_k`
// within `|s| x^T (M + eps J) y` (`bound.rs`, `MU` and "Limb spectra"), `M` the recombination's
// matrix (mul or sqr), `x = (|ea|, |oa|)` and `y = (|eb|, |ob|)` the operands' halves at the pair,
// `eps` the shift's share of the kernel's constant and `J` all ones.
#[test]
fn test_shifted_recombination_stays_within_limb_mu() {
    use crate::bound::{LIMB_MU_EVEN, LIMB_MU_ODD};
    use crate::product::recombine_shift;
    let t = Tuning::default();
    let mut rng = StdRng::seed_from_u64(97);
    let mut worst = [0.0f64; 3];
    let mut worst_point = 0.0f64;
    let scale = |a: DdC, s: f64| DdC { re: Dd { hi: a.re.hi * s, lo: a.re.lo * s }, im: Dd { hi: a.im.hi * s, lo: a.im.lo * s } };
    let (r2, r5, bw) = (2f64.sqrt(), 5f64.sqrt(), BETA_W as f64 / 65_536.0);
    let m_mul = [[2.0 * r2 + 5.0, 2.0 * r2 + 5.0], [4.0 * r2 + 2.0, 6.0 * r2 + 2.0 + bw]];
    let m_sqr = [[r5 + 5.0, 3.0 * r2 + 2.0], [3.0 * r2 + 2.0, r5 + 4.0 * r2 + 2.0 + bw]];
    let abs = |z: DdC| z.re.hi.hypot(z.im.hi);
    for m in test_sizes(if RELEASE { 1 << 13 } else { 1 << 8 }, 1) {
        let mut words = vec![0u64; product_table_words(2 * m).unwrap()];
        let lent = ProductLent::build(2 * m, &mut words);
        let roots = exact_roots(&lent.complex, m);
        for kind in 0..2 {
            let spectrum = |rng: &mut StdRng| -> Vec<Complex> {
                (0..m)
                    .map(|k| match kind {
                        0 => Complex::new(rng.gen_range(-1.0..1.0), rng.gen_range(-1.0..1.0)),
                        _ => if k % 61 < 3 { Complex::new(rng.gen_range(-1.0..1.0), rng.gen_range(-1.0..1.0)) } else { Complex::ZERO },
                    })
                    .collect()
            };
            let (za, zb0) = (spectrum(&mut rng), spectrum(&mut rng));
            for sqr in [false, true] {
                let zb = if sqr { za.clone() } else { zb0.clone() };
                let mut nat_a: Vec<DdC> = za.iter().map(|&z| ddc(z)).collect();
                let mut nat_b: Vec<DdC> = zb.iter().map(|&z| ddc(z)).collect();
                fft_natural_order(&mut nat_a, &t);
                fft_natural_order(&mut nat_b, &t);
                // The product's halves `(4 E_k, 4 O_k)` at every natural `k`, and the operands'
                // `x_k = (|ea|, |oa|)`, `y_k = (|eb|, |ob|)`.
                let (halves, xy): (Vec<(DdC, DdC)>, Vec<_>) = (0..m)
                    .map(|k| {
                        let mk = (m - k) % m;
                        let (ea, da) = (dc_add(nat_a[k], dc_conj(nat_a[mk])), dc_sub(nat_a[k], dc_conj(nat_a[mk])));
                        let (eb, db) = (dc_add(nat_b[k], dc_conj(nat_b[mk])), dc_sub(nat_b[k], dc_conj(nat_b[mk])));
                        let oa = DdC { re: da.im, im: da.re.neg() };
                        let ob = DdC { re: db.im, im: db.re.neg() };
                        let h = (dc_add(ea.mul(eb), oa.mul(ob).mul(root_dd(k, m))), dc_add(ea.mul(ob), oa.mul(eb)));
                        (h, ([abs(ea), abs(oa)], [abs(eb), abs(ob)]))
                    })
                    .unzip();
                let mat = if sqr { m_sqr } else { m_mul };
                let norm = |z: &[Complex]| z.iter().map(|c| c.re * c.re + c.im * c.im).sum::<f64>().sqrt();
                let digits = [0, 0, 1, 2, 3, 2 * m - 1, m, m + 1, 2 * rng.gen_range(1..m), 2 * rng.gen_range(1..m) + 1];
                for (i, &d) in digits.iter().enumerate() {
                    let (e, odd) = (d / 2, d % 2 == 1);
                    let s = if i % 2 == 0 { 1.0 } else { -1.0 } * f64::from(1u32 << (3 * i % 16));
                    let s1 = if e % 2 == 1 { -s } else { s };
                    // The exact shift: `(E, O)` to `(w O, E)` for one digit, both times `w^(e k) s`.
                    let mut want: Vec<DdC> = (0..m)
                        .map(|k| {
                            let (ec, oc) = halves[k];
                            let (ec, oc) = if odd { (oc.mul(root_dd(k, m)), ec) } else { (ec, oc) };
                            let tau = scale(root_dd(e * k % m, m), s);
                            let (ec, oc) = (ec.mul(tau), oc.mul(tau));
                            dc_add(ec, DdC { re: oc.im.neg(), im: oc.re })
                        })
                        .collect();
                    fft_transform_order(&mut want, &t);
                    let (which, mu) = if odd { (2, LIMB_MU_ODD) } else if e != 0 { (1, LIMB_MU_EVEN) } else { (0, MU) };
                    let allowed = 8.0 * (mu as f64 / 65_536.0 * U) * s.abs() * norm(&za) * norm(&zb);
                    // Each output's own bound `|s| x^T (M + eps J) y u`, in the transform's order.
                    let eps = (mu - MU) as f64 / 65_536.0;
                    let mut per_point: Vec<f64> = xy
                        .iter()
                        .map(|(x, y)| {
                            let form = (0..2).map(|i| (0..2).map(|j| x[i] * (mat[i][j] + eps) * y[j]).sum::<f64>()).sum::<f64>();
                            form * U * s.abs() * (1.0 + 1e-9)
                        })
                        .collect();
                    fft_transform_order(&mut per_point, &t);
                    each_backend(|_, on| {
                        let mut got = vec![Complex::new(f64::NAN, f64::NAN); m];
                        let mut slot = core::mem::MaybeUninit::uninit();
                        let twists = (e != 0).then(|| RunTwists::init(&mut slot, m, e, s, 16 << (i % 4)));
                        let zbs: &[Complex] = if sqr { &[] } else { &zb };
                        macro_rules! go {
                            ($sqr:literal, $odd:literal) => {
                                match (e != 0, s != 1.0) {
                                    (true, _) => recombine_shift::<$sqr, true, $odd, false, true>(&mut got, &za, zbs, lent.recombine, &roots, twists, (s, s1)),
                                    (false, true) => recombine_shift::<$sqr, true, $odd, true, false>(&mut got, &za, zbs, lent.recombine, &roots, None, (s, s1)),
                                    (false, false) => recombine_shift::<$sqr, true, $odd, false, false>(&mut got, &za, zbs, lent.recombine, &roots, None, (s, s1)),
                                }
                            };
                        }
                        match (sqr, odd) {
                            (true, true) => go!(true, true),
                            (true, false) => go!(true, false),
                            (false, true) => go!(false, true),
                            (false, false) => go!(false, false),
                        }
                        for (p, ((&g, &w), &b)) in got.iter().zip(&want).zip(&per_point).enumerate() {
                            let err = dc_dist(g, w);
                            assert!(err <= b, "shifted recombination at m={m}, {d} digits, s {s} (sqr {sqr}, {on}), point {p}: {err} past x^T (M + eps J) y |s| = {b}");
                            if b > 0.0 {
                                worst_point = worst_point.max(err / b);
                            }
                        }
                        let ratio = got.iter().zip(&want).map(|(&g, &w)| dc_dist(g, w)).sum::<f64>() / allowed;
                        assert!(ratio <= 1.0, "shifted recombination at m={m}, {d} digits, s {s} (sqr {sqr}, {on}): {ratio} of 8 mu |s| |Za| |Zb|");
                        worst[which] = worst[which].max(ratio);
                    });
                }
            }
        }
    }
    println!("shifted recombination: worst {:.4} (scaled), {:.4} (twisted), {:.4} (odd) of 8 mu |s| |Za| |Zb|", worst[0], worst[1], worst[2]);
    println!("shifted recombination: worst output {worst_point:.4} of its x^T (M + eps J) y |s|");
}
