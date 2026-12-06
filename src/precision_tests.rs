//! Precision suite for the `Product` exactness proof (`bound.rs`): a mechanized derivation of every
//! butterfly core's rounding constants, independent high-precision references, twiddle and kernel
//! conformance, whole-transform conformance, and adversarial end-to-end products at the proven
//! boundary.

use crate::simd::{root_dd, Complex, Dd, DdC, Lanes};
use crate::twiddles::{FftBackward, FftDir, FftForward};
use std::cell::RefCell;

const U: f64 = 1.0 / 9_007_199_254_740_992.0; // 2^-53
// Upward slack for this file's own `f64` arithmetic on bounds (each a few hundred roundings deep).
const SLACK: f64 = 1.0 + 1.0 / (1u64 << 40) as f64;

// -----------------------------------------------------------------------------
// Rigorous small-matrix spectral norms
// -----------------------------------------------------------------------------

/// An upper bound on the spectral norm of the real matrix `a` (rows of equal length).
///
/// `||A||^2 = rho(G)` for the Gram matrix `G` on `A`'s smaller side; `rho(G) <= rho(|G|) <= rho(H)`
/// for any `H >= |G|` entrywise, here `H = |fl(G)| + 2 (k + 2) u |A|^T |A|` (`k` the inner
/// dimension bounds every entry's rounding error); and `rho(H) <= max_i (H v)_i / v_i` for every
/// `v > 0` (Collatz-Wielandt), with `v` from power iteration so the bound is nearly tight.
pub(crate) fn spectral_upper(a: &[Vec<f64>]) -> f64 {
    let p = a.len();
    if p == 0 || a[0].is_empty() {
        return 0.0;
    }
    let q = a[0].len();
    let (n, k) = if q <= p { (q, p) } else { (p, q) };
    let at = |i: usize, j: usize| if q <= p { a[i][j] } else { a[j][i] }; // a `k x n` view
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
    let mut lambda = 0.0f64;
    for (row, &vi) in h.iter().zip(&v) {
        let hv: f64 = row.iter().zip(&v).map(|(x, y)| x * y).sum();
        lambda = lambda.max(hv / vi);
    }
    lambda.sqrt() * SLACK
}

// The spectral norm of the 2x2 real block `[[a, b], [c, d]]`, rounded up.
fn spectral_2x2(a: f64, b: f64, c: f64, d: f64) -> f64 {
    let s = a * a + b * b + c * c + d * d;
    let det = (a * d - b * c).abs();
    let disc = (s * s - 4.0 * det * det).max(0.0).sqrt();
    ((s + disc) / 2.0).sqrt() * SLACK * SLACK
}

// -----------------------------------------------------------------------------
// `Tracked`: a symbolic `Lanes` that derives a butterfly core's error constants from its code
// -----------------------------------------------------------------------------
//
// A `Tracked` value is *exactly* `lin . x + sum_o err[o] delta_o`, where `x` are the core's real
// inputs (complex input `i` is `x[2i] + i x[2i+1]`), `lin` its exact linear form in double-double
// (built from the `f64` constants the code really uses), and `delta_o` the rounding error of
// operation `o`: `|delta_o| <= u |r_o|` for `r_o` that operation's exact result on its computed
// operands. `fmadd`/`fnmadd` are modelled unfused (a rounded product, then a rounded sum), which
// bounds every fused backend too: fusing only sets the product's `delta` to zero and leaves the
// sum's within its bound. Products by `0`, `+-1` and powers of two are exact; `vneg` is exact.
//
// So a core's outputs are `y^ = L x + sum_o g_o delta_o`, and against the exact DFT `F`,
// `y^ - F x = (L - F) x + sum_o g_o delta_o`: `L - F` is the literal constants' representation
// error, measured directly; the rounding part is bounded in two norms.

const MAX_REAL_IN: usize = 14;
const MAX_SOURCES: usize = 160;

#[derive(Clone, Copy)]
pub(crate) struct Tracked {
    konst: Option<f64>,
    depth: u32,
    lin: [Dd; MAX_REAL_IN],
    err: [f64; MAX_SOURCES],
}

// One rounding: the exact linear form of its exact result `r_o`, and bounds on the part of `r_o`
// due to earlier roundings per unit `||x||_2` (`e2`) and per unit `sum_i |x_i|` (`e1`).
#[derive(Clone)]
struct Source {
    depth: u32,
    lin: [f64; MAX_REAL_IN],
    e2: f64,
    e1: f64,
}

thread_local! {
    static SOURCES: RefCell<Vec<Source>> = const { RefCell::new(Vec::new()) };
}

fn norm2(lin: &[f64]) -> f64 {
    lin.iter().map(|c| c * c).sum::<f64>().sqrt()
}

// `max_i |coefficient of x_i|` for a real form: `|re(c x)| <= |c| |x|` per complex input.
fn norm_inf_complex(lin: &[f64]) -> f64 {
    lin.chunks(2).map(|p| p[0].hypot(p[1])).fold(0.0, f64::max)
}

impl Source {
    // `|delta| <= d2 ||x||_2` and `|delta| <= d1 sum_i |x_i|`.
    fn d2(&self) -> f64 {
        U * (norm2(&self.lin) * SLACK + self.e2)
    }
    fn d1(&self) -> f64 {
        U * (norm_inf_complex(&self.lin) * SLACK + self.e1)
    }
}

fn exact_multiplier(c: f64) -> bool {
    c == 0.0 || (c.abs().to_bits() & ((1u64 << 52) - 1)) == 0
}

impl Tracked {
    fn zero() -> Self {
        Tracked { konst: None, depth: 0, lin: [Dd::ZERO; MAX_REAL_IN], err: [0.0; MAX_SOURCES] }
    }

    fn input(real: usize) -> Self {
        let mut t = Tracked::zero();
        t.lin[real] = Dd::ONE;
        t
    }

    fn lin_f64(&self) -> [f64; MAX_REAL_IN] {
        self.lin.map(|d| d.hi + d.lo)
    }

    // Bounds on `|this - lin . x|` per unit `||x||_2` and per unit `sum_i |x_i|`.
    fn err_bounds(&self) -> (f64, f64) {
        SOURCES.with(|s| {
            let s = s.borrow();
            s.iter().enumerate().fold((0.0, 0.0), |(a, b), (o, src)| {
                (a + self.err[o].abs() * src.d2(), b + self.err[o].abs() * src.d1())
            })
        })
    }

    fn rounded(mut self) -> Self {
        let (e2, e1) = self.err_bounds();
        let src = Source { depth: self.depth, lin: self.lin_f64(), e2: e2 * SLACK, e1: e1 * SLACK };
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
        let mut out = Tracked::zero();
        for i in 0..MAX_REAL_IN {
            out.lin[i] = if sign > 0.0 { self.lin[i].add(rhs.lin[i]) } else { self.lin[i].sub(rhs.lin[i]) };
        }
        for i in 0..MAX_SOURCES {
            out.err[i] = self.err[i] + sign * rhs.err[i];
        }
        out.depth = self.depth.max(rhs.depth) + 1;
        out.rounded()
    }

    fn scaled(self, c: f64) -> Self {
        let mut out = Tracked::zero();
        for i in 0..MAX_REAL_IN {
            out.lin[i] = self.lin[i].mul(Dd { hi: c, lo: 0.0 });
        }
        for i in 0..MAX_SOURCES {
            out.err[i] = c * self.err[i];
        }
        if exact_multiplier(c) {
            out.depth = self.depth;
            return out;
        }
        out.depth = self.depth + 1;
        out.rounded()
    }

    pub(crate) fn reset() {
        SOURCES.with(|s| s.borrow_mut().clear());
    }
}

impl Lanes for Tracked {
    const N: usize = 1;
    fn splat(x: f64) -> Self {
        Tracked { konst: Some(x), ..Tracked::zero() }
    }
    unsafe fn load(_: *const f64) -> Self {
        unreachable!("`Tracked` runs pure cores only")
    }
    unsafe fn store(self, _: *mut f64) {
        unreachable!("`Tracked` runs pure cores only")
    }
    unsafe fn load_complex(_: *const Complex) -> (Self, Self) {
        unreachable!("`Tracked` runs pure cores only")
    }
    unsafe fn store_complex(_: *mut Complex, _: Self, _: Self) {
        unreachable!("`Tracked` runs pure cores only")
    }
    unsafe fn load_complex_rev(_: *const Complex) -> (Self, Self) {
        unreachable!("`Tracked` runs pure cores only")
    }
    unsafe fn store_complex_rev(_: *mut Complex, _: Self, _: Self) {
        unreachable!("`Tracked` runs pure cores only")
    }
    fn vadd(self, rhs: Self) -> Self {
        self.combine(rhs, 1.0)
    }
    fn vsub(self, rhs: Self) -> Self {
        self.combine(rhs, -1.0)
    }
    fn vmul(self, rhs: Self) -> Self {
        match (self.konst, rhs.konst) {
            (Some(c), None) => rhs.scaled(c),
            (None, Some(c)) => self.scaled(c),
            _ => panic!("cores multiply data only by constants"),
        }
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
    fn vabs(self) -> Self {
        unreachable!("`Tracked` runs pure cores only")
    }
    fn vmax(self, _: Self) -> Self {
        unreachable!("`Tracked` runs pure cores only")
    }
    fn vround(self) -> Self {
        unreachable!("`Tracked` runs pure cores only")
    }
    fn fmadd(self, b: Self, c: Self) -> Self {
        self.vmul(b).vadd(c)
    }
    fn fnmadd(self, b: Self, c: Self) -> Self {
        c.vsub(self.vmul(b))
    }
    fn split<const H: usize>(_: Self, _: Self) -> (Self, Self) {
        unreachable!("`Tracked` runs pure cores only")
    }
    fn join<const H: usize>(_: Self, _: Self) -> (Self, Self) {
        unreachable!("`Tracked` runs pure cores only")
    }
}

pub(crate) type Tc = (Tracked, Tracked);

pub(crate) fn tracked_inputs(r: usize) -> Vec<Tc> {
    assert!(2 * r <= MAX_REAL_IN);
    (0..r).map(|i| (Tracked::input(2 * i), Tracked::input(2 * i + 1))).collect()
}

/// The exact DFT a core computes: the root of unity nearest each complex coefficient of its
/// outputs' linear forms, checked complex-linear and unitary (`F F^H = r I`).
pub(crate) fn core_dft(r: usize, outs: &[Tc]) -> Vec<Vec<DdC>> {
    // `F`: the root of unity nearest each complex coefficient, checked complex-linear and unitary.
    let mut f = vec![vec![DdC::ONE; r]; r];
    for (j, (y, row)) in outs.iter().zip(f.iter_mut()).enumerate() {
        for (i, entry) in row.iter_mut().enumerate() {
            let (a, b) = (y.0.lin[2 * i].hi, y.0.lin[2 * i + 1].hi);
            let (c, d) = (y.1.lin[2 * i].hi, y.1.lin[2 * i + 1].hi);
            // A complex coefficient `a + i c` acts on `x_i` as `[[a, -c], [c, a]]`.
            assert!((d - a).abs() < 1e-9 && (b + c).abs() < 1e-9, "output {j} is not complex-linear in input {i}");
            let turn = (-c).atan2(a) / core::f64::consts::TAU; // `w_r^k = e^(-2 pi i k / r)`
            let k = ((turn * r as f64).round() as i64).rem_euclid(r as i64) as usize;
            *entry = root_dd(k, r);
            let (fr, fi) = (entry.re.hi, entry.im.hi);
            assert!((fr - a).abs() < 1e-9 && (fi - c).abs() < 1e-9, "output {j} input {i}: {a} + {c} i is no root of unity");
        }
    }
    for j in 0..r {
        for l in 0..r {
            let dot = (0..r).fold((0.0, 0.0), |(sr, si), i| {
                let (a, b) = (f[j][i].re.hi, f[j][i].im.hi);
                let (c, d) = (f[l][i].re.hi, -f[l][i].im.hi);
                (sr + a * c - b * d, si + a * d + b * c)
            });
            let want = if j == l { r as f64 } else { 0.0 };
            assert!((dot.0 - want).abs() < 1e-9 && dot.1.abs() < 1e-9, "rows {j}, {l} of the core are not a DFT's");
        }
    }
    f
}

/// A core's rounding constants in units of `u`, against the exact DFT `F` its outputs compute
/// (entries `w_r^k`, in whatever row and column order the core uses):
/// `eta`: `||y^ - F x||_2 <= eta u ||F x||_2 = eta u sqrt(r) ||x||_2`, and
/// `kappa`: `|y^_j - (F x)_j| <= kappa u sum_i |x_i|` for every output `j`, for all inputs.
pub(crate) fn core_constants(r: usize, outs: &[Tc]) -> (f64, f64) {
    assert_eq!(outs.len(), r);
    let n = 2 * r;
    let f = core_dft(r, outs);
    // `L - F` as a real `2r x 2r` matrix.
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

    // eta: over any partition of the roundings into groups `d`, `sum_d ||G_d||_2 ||delta_d||_2`
    // with `||delta_d||_2 <= u (||R_d||_2 + ||e2_d||_2) ||x||_2`: the better of by-depth and one group.
    let group_bound = |members: &[usize]| -> f64 {
        if members.is_empty() {
            return 0.0;
        }
        let gt: Vec<Vec<f64>> = members.iter().map(|&o| g(o)).collect(); // `G^T`, same norm
        let rows: Vec<Vec<f64>> = members.iter().map(|&o| sources[o].lin[..n].to_vec()).collect();
        let e2 = members.iter().map(|&o| sources[o].e2 * sources[o].e2).sum::<f64>().sqrt();
        spectral_upper(&gt) * U * (spectral_upper(&rows) + e2 * SLACK) * SLACK
    };
    let max_depth = sources.iter().map(|s| s.depth).max().unwrap_or(0);
    let by_depth: f64 = (0..=max_depth)
        .map(|d| group_bound(&(0..sources.len()).filter(|&o| sources[o].depth == d).collect::<Vec<_>>()))
        .sum();
    let one_group = group_bound(&(0..sources.len()).collect::<Vec<_>>());
    let eta_abs = (spectral_upper(&delta) + by_depth.min(one_group)) * SLACK;
    let eta = eta_abs / (r as f64).sqrt() / U * SLACK;

    // kappa: per output `j` and input `i` (the extreme points of the complex l1 ball), roundings
    // paired re/im: for a pair `(o, p)`, `h_o d_o + h_p d_p = h_o (d_o + i d_p) + (h_p - i h_o) d_p`
    // and `|d_o + i d_p| <= u |r_o + i r_p|`, whose coefficient on `x_i` is at most
    // `(|al - i be| + |al + i be|) / 2` for `al = lin_o[2i] + i lin_p[2i]`, `be` likewise on `2i+1`
    // (exactly `|c_i|` when `r_o + i r_p` is complex-linear). Any pairing gives a valid bound.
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
    let mut partner: Vec<Option<usize>> = vec![None; m]; // `Some(p)` on the re member
    let mut used = vec![false; m];
    for o in 0..m {
        if used[o] {
            continue;
        }
        let best = (0..m).filter(|&p| p != o && !used[p]).map(|p| (anti(o, p), p)).min_by(|a, b| a.0.total_cmp(&b.0));
        if let Some((mm, p)) = best {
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
                        let mis = (hp.0 + ho.1).hypot(hp.1 - ho.0);
                        bound += ho.0.hypot(ho.1) * pair + mis * U * coef(sp);
                    }
                    None if used[o] => {} // an im member: counted with its pair
                    None => bound += ho.0.hypot(ho.1) * U * coef(s),
                }
            }
            kappa = kappa.max(bound * SLACK);
        }
    }
    (eta, kappa * SLACK / U)
}

// Run the radix-`r` core (with its input sums, as the `pass_*` loops form them) on `x`.
pub(crate) fn apply_core<V: Lanes, D: FftDir>(r: usize, x: &[(V, V)]) -> Vec<(V, V)> {
    use crate::simd::{cadd, csub};
    use crate::transform::{bfly3_core, bfly4_core, bfly5_core, bfly7_core};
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
            let ts = (cadd(x[1], x[4]), cadd(x[2], x[3]), csub(x[1], x[4]), csub(x[2], x[3]));
            let (a, b, c, d, e) = bfly5_core::<V, D>(x[0], ts);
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

fn run_core<D: FftDir>(r: usize) -> (f64, f64) {
    Tracked::reset();
    let outs = apply_core::<Tracked, D>(r, &tracked_inputs(r));
    core_constants(r, &outs)
}

/// Every core's derived `(r, eta_fwd, eta_bwd, kappa_fwd, kappa_bwd)` in units of `u`.
pub(crate) fn derived_core_constants() -> [(usize, f64, f64, f64, f64); 5] {
    [2, 3, 4, 5, 7].map(|r| {
        let (ef, kf) = run_core::<FftForward>(r);
        let (eb, kb) = run_core::<FftBackward>(r);
        (r, ef, eb, kf, kb)
    })
}

#[test]
fn test_core_constants_derived() {
    for (r, ef, eb, kf, kb) in derived_core_constants() {
        println!("radix-{r} core: eta {ef:.9} / {eb:.9} u, kappa {kf:.9} / {kb:.9} u (forward / backward)");
    }
}

#[test]
fn test_core_constants_cover_derivation() {
    for (r, ef, eb, kf, kb) in derived_core_constants() {
        let (eta, kappa) = crate::bound::core_constant(r);
        assert!(ef.max(eb) <= eta, "radix-{r}: derived eta {} exceeds bound.rs's {eta}", ef.max(eb));
        assert!(kf.max(kb) <= kappa, "radix-{r}: derived kappa {} exceeds bound.rs's {kappa}", kf.max(kb));
        // Committed constants stay tight: within 2^-14 u of the derivation.
        assert!(eta - ef.max(eb) < 1e-4 && kappa - kf.max(kb) < 1e-4, "radix-{r}: bound.rs's constants are loose");
    }
}

// -----------------------------------------------------------------------------
// An independent reference: 124-bit fixed-point sin/cos with pi by Machin's formula
// -----------------------------------------------------------------------------

const FX_BITS: u32 = 124;
const FX_ONE: i128 = 1 << FX_BITS;
type Fx = i128;

// A twiddle checker: the table value, its exact root, and what it is.
type See<'a> = dyn FnMut(Complex, (Fx, Fx), &str) + 'a;

// `a * b` in fixed point via the full 256-bit product, truncated (error below one unit, `2^-124`).
// Operands below 2 in magnitude, so the result fits.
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

// `arctan(1 / x)` by its alternating series (each term truncated: error below 40 units).
fn fx_atan_inv(x: i128) -> Fx {
    let (mut power, mut sum, mut k) = (FX_ONE / x, 0i128, 0i128);
    while power != 0 {
        let term = power / (2 * k + 1);
        sum += if k % 2 == 0 { term } else { -term };
        power /= x * x;
        k += 1;
    }
    sum
}

// `pi / 2 = 2 (4 arctan(1/5) - arctan(1/239))` (error below `2^-115`).
fn fx_half_pi() -> Fx {
    2 * (4 * fx_atan_inv(5) - fx_atan_inv(239))
}

// `(sin, cos)` of `phi` in `[0, pi/4]` by Taylor series (error below `2^-118`).
fn fx_taylor(phi: Fx) -> (Fx, Fx) {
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
    (s, c)
}

/// `(sin, cos)` of `2 pi k / n` in fixed point, error below `2^-112`, from a quadrant reduction
/// independent of `sin_cos_dd`'s octants.
pub(crate) fn fx_sin_cos(k: usize, n: usize, half_pi: Fx) -> (Fx, Fx) {
    let (k, n) = ((k % n) as u128, n as u128);
    let t = 4 * k;
    let (quadrant, rho) = (t / n, t % n);
    let (swap, r) = if 2 * rho > n { (true, n - rho) } else { (false, rho) };
    // `phi = (pi/2) r / n` exactly up to one unit: split `half_pi` by `n` first.
    let hp = half_pi as u128;
    let phi = ((hp / n) * r + (hp % n) * r / n) as i128;
    let (s, c) = fx_taylor(phi);
    let (s, c) = if swap { (c, s) } else { (s, c) };
    match quadrant {
        0 => (s, c),
        1 => (c, -s),
        2 => (-s, -c),
        _ => (-c, s),
    }
}

fn fx_of(x: f64) -> Fx {
    (x * FX_ONE as f64) as i128
}

fn fx_of_dd(d: Dd) -> Fx {
    fx_of(d.hi) + fx_of(d.lo)
}

fn fx_to_f64(x: Fx) -> f64 {
    x as f64 / FX_ONE as f64
}

#[test]
fn test_fixed_point_reference_identities() {
    let hp = fx_half_pi();
    let near = |a: Fx, b: Fx| (a - b).abs() < 1 << 14; // within 2^-110
    // pi/2 agrees with `f64`'s to its precision.
    assert!((fx_to_f64(hp) - core::f64::consts::FRAC_PI_2).abs() < 1e-15);
    let half = FX_ONE / 2;
    assert!(near(fx_sin_cos(1, 12, hp).0, half), "sin(pi/6)");
    assert!(near(fx_sin_cos(1, 6, hp).1, half), "cos(pi/3)");
    let (s, c) = fx_sin_cos(1, 8, hp);
    assert!(near(s, c) && near(fx_mul(s, s), half), "pi/4");
    assert_eq!(fx_sin_cos(3, 12, hp), (FX_ONE, 0), "pi/2");
    // sin(3x) = 3 sin x - 4 sin^3 x, and Pythagoras, across many angles and quadrants.
    for n in [7usize, 25, 360, 1000, 65_536, 1 << 30] {
        for k in [1usize, 2, n / 3, n / 2 - 1, n - 1, 12_345 % n] {
            let (s, c) = fx_sin_cos(k, n, hp);
            assert!(near(fx_mul(s, s) + fx_mul(c, c), FX_ONE), "pythagoras at {k}/{n}");
            if ((3 * k) as u128) < n as u128 * 4 {
                let s3 = fx_sin_cos(3 * k, n, hp).0;
                let want = 3 * s - 4 * fx_mul(fx_mul(s, s), s);
                assert!(near(s3, want), "triple angle at {k}/{n}");
            }
        }
    }
}

// -----------------------------------------------------------------------------
// `sin_cos_dd` and every twiddle table against the reference
// -----------------------------------------------------------------------------

const RELEASE: bool = !cfg!(debug_assertions);

// The backend a `cap_lanes` value selects, for messages.
fn backend(cap: usize) -> &'static str {
    if cap == 1 { "scalar" } else { "native SIMD" }
}

#[test]
fn test_sin_cos_dd_is_within_2_pow_minus_100() {
    use crate::simd::sin_cos_dd;
    let hp = fx_half_pi();
    let mut worst = 0.0f64;
    let mut check = |k: usize, n: usize| {
        let (s, c) = sin_cos_dd(k, n);
        let (rs, rc) = fx_sin_cos(k, n, hp);
        let e = fx_to_f64((fx_of_dd(s) - rs).abs()).max(fx_to_f64((fx_of_dd(c) - rc).abs()));
        worst = worst.max(e);
        assert!(e <= 2f64.powi(-100), "sin_cos_dd({k}, {n}) is off by 2^{:.1}", e.log2());
    };
    let exhaustive = if RELEASE { 1 << 11 } else { 1 << 7 };
    for n in 1..=exhaustive {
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

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

// Reference roots `w_n^e = (cos, -sin)(2 pi e / n)` for every `e < n`, in fixed point.
fn fx_roots(n: usize) -> Vec<(Fx, Fx)> {
    let hp = fx_half_pi();
    (0..n)
        .map(|e| {
            let (s, c) = fx_sin_cos(e, n, hp);
            (c, -s)
        })
        .collect()
}

// `|w~ - w|` in units of `u`.
fn root_error(w: Complex, (re, im): (Fx, Fx)) -> f64 {
    let dr = fx_to_f64(fx_of(w.re) - re);
    let di = fx_to_f64(fx_of(w.im) - im);
    dr.hypot(di) / U
}

const BETA_U: f64 = crate::bound::BETA as f64 / 65_536.0;

// Every entry of `n`'s complex tables and, for a product's `m = n`, its recombination table,
// checked against its exact root; returns the worst error in `u`.
fn check_tables(n: usize, with_recombine: bool) -> f64 {
    use crate::size::product_table_words;
    use crate::transform::turned_bits;
    use crate::twiddles::{stages_with_legs, ProductLent, SliceFftTwiddles, Tables};
    let roots = fx_roots(n);
    let at = |e: usize, order: usize| roots[(e % order) * (n / order)];
    let mut worst = 0.0f64;
    let mut see = |w: Complex, want: (Fx, Fx), what: &str| {
        let e = root_error(w, want);
        assert!(e <= BETA_U, "{what} at n={n}: error {e} u");
        worst = worst.max(e);
    };
    let mut words = vec![0u64; product_table_words(2 * n).unwrap()];
    let check_complex = |tw: &SliceFftTwiddles<'_>, see: &mut See<'_>| {
        let (outer, core) = stages_with_legs(n);
        for &(radix, len, _) in outer.iter().filter(|s| s.0 != 0) {
            let tbl = tw.stage(radix, len);
            let leg = len / radix;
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
        let lent = ProductLent::build(2 * n, &mut words);
        check_complex(&lent.complex, &mut see);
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
        let mut buf = vec![Complex::ZERO; crate::size::fft_table_points(n)];
        let tw = SliceFftTwiddles::build(n, &mut buf);
        check_complex(&tw, &mut see);
    }
    worst
}

fn sizes_up_to(max: usize) -> Vec<usize> {
    let mut v: Vec<usize> = crate::size::FFT_ODD_PARTS
        .iter()
        .flat_map(|&o| (1..usize::BITS).map(move |t| o << t).take_while(move |&m| m <= max))
        .collect();
    v.sort_unstable();
    v
}

// All valid complex transform sizes including odd ones (`twos == 0`).
fn all_sizes_up_to(max: usize) -> Vec<usize> {
    let mut v: Vec<usize> = crate::size::FFT_ODD_PARTS
        .iter()
        .flat_map(|&o| (0..usize::BITS).map(move |t| o << t).take_while(move |&m| m <= max))
        .collect();
    v.sort_unstable();
    v
}

#[test]
fn test_every_twiddle_is_within_beta() {
    let max = if RELEASE { 1 << 16 } else { 1 << 10 };
    let mut worst = 0.0f64;
    for n in sizes_up_to(max) {
        worst = worst.max(check_tables(n, true));
    }
    if RELEASE {
        for n in [1 << 18, 45 << 13, 27 << 14, 7 << 16] {
            worst = worst.max(check_tables(n, false));
        }
    }
    println!("worst table twiddle: {worst:.6} u (beta = {BETA_U:.6} u)");
}

#[test]
fn test_tables_are_bit_identical_across_backends() {
    use crate::simd::cap_lanes;
    use crate::size::product_table_words;
    use crate::twiddles::ProductLent;
    // Built from a 64-byte boundary, so every build lays its tables out alike.
    let build = |digits: usize| {
        let need = product_table_words(digits).unwrap();
        let mut words = vec![0u64; need + 8];
        let at = (words.as_ptr() as usize).wrapping_neg() % 64 / 8;
        ProductLent::build(digits, &mut words[at..at + need]);
        words[at..at + need].to_vec()
    };
    for n in sizes_up_to(if RELEASE { 1 << 15 } else { 1 << 9 }) {
        cap_lanes(1);
        let scalar = build(2 * n);
        for cap in [2, 4, usize::MAX] {
            cap_lanes(cap);
            assert!(build(2 * n) == scalar, "tables differ from scalar at n={n} with {cap} lanes");
        }
    }
    cap_lanes(usize::MAX);
}

#[test]
fn test_literal_constants_are_correctly_rounded() {
    use crate::transform::*;
    let hp = fx_half_pi();
    let sc = |k: usize, n: usize| fx_sin_cos(k, n, hp);
    let cases: [(f64, Fx, &str); 14] = [
        (R3_S1, sc(1, 3).0, "R3_S1"),
        (R5_C2, (sc(1, 5).1 - sc(2, 5).1) / 2, "R5_C2"),
        (R5_S1, sc(1, 5).0, "R5_S1"),
        (R5_S2, sc(2, 5).0, "R5_S2"),
        (R7_C1, sc(1, 7).1, "R7_C1"),
        (R7_C2, sc(2, 7).1, "R7_C2"),
        (R7_C3, sc(3, 7).1, "R7_C3"),
        (R7_S1, sc(1, 7).0, "R7_S1"),
        (R7_S2, sc(2, 7).0, "R7_S2"),
        (R7_S3, sc(3, 7).0, "R7_S3"),
        (SQRT1_2, sc(1, 8).1, "SQRT1_2"),
        (COS_PI_8, sc(1, 16).1, "COS_PI_8"),
        (SIN_PI_8, sc(1, 16).0, "SIN_PI_8"),
        (0.5, sc(1, 12).0, "1/2"),
    ];
    for (c, want, name) in cases {
        let half_ulp = 2f64.powi(c.abs().log2().floor() as i32 - 53);
        let err = fx_to_f64((fx_of(c) - want).abs());
        assert!(err <= half_ulp, "{name} = {c} is {err} from its value (half an ulp is {half_ulp})");
    }
    // The narrow layers' literal roots are each within `beta` of `w_(2H)^j`.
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

fn dd(x: f64) -> Dd {
    Dd { hi: x, lo: 0.0 }
}

fn ddc(z: Complex) -> DdC {
    DdC { re: dd(z.re), im: dd(z.im) }
}

fn dc_add(a: DdC, b: DdC) -> DdC {
    DdC { re: a.re.add(b.re), im: a.im.add(b.im) }
}

fn dc_sub(a: DdC, b: DdC) -> DdC {
    DdC { re: a.re.sub(b.re), im: a.im.sub(b.im) }
}

fn dc_conj(a: DdC) -> DdC {
    DdC { re: a.re, im: a.im.neg() }
}

// `-i a`.
fn dc_neg_i(a: DdC) -> DdC {
    DdC { re: a.im, im: a.re.neg() }
}

// `i a`.
fn dc_i(a: DdC) -> DdC {
    DdC { re: a.im.neg(), im: a.re }
}

// `|w~ - w|` for a computed `w~`.
fn dc_dist(w: Complex, exact: DdC) -> f64 {
    exact.re.sub(dd(w.re)).hi.hypot(exact.im.sub(dd(w.im)).hi)
}

fn dc_abs(a: DdC) -> f64 {
    a.re.hi.hypot(a.im.hi)
}

/// The DFT of `x` in natural order, `X_k = sum_j x_j w_n^(+-jk)` (`inv` conjugates the roots), in
/// double-double: mixed-radix decimation in time over exact roots, relative error near `2^-100`.
pub(crate) fn dd_dft(x: &[DdC], inv: bool) -> Vec<DdC> {
    let n = x.len();
    let roots: Vec<DdC> = (0..n).map(|e| {
        let w = root_dd(e, n);
        if inv { dc_conj(w) } else { w }
    }).collect();
    fn rec(x: &[DdC], start: usize, stride: usize, n: usize, roots: &[DdC], rs: usize) -> Vec<DdC> {
        if n == 1 {
            return vec![x[start]];
        }
        let p = [2, 3, 5, 7].into_iter().find(|&p| n.is_multiple_of(p)).unwrap_or(n);
        let m = n / p;
        let subs: Vec<Vec<DdC>> = (0..p).map(|r| rec(x, start + r * stride, stride * p, m, roots, rs * p)).collect();
        let total = roots.len();
        let mut out = vec![DdC { re: Dd::ZERO, im: Dd::ZERO }; n];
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
            let fast = dd_dft(&x, inv);
            for (k, &got) in fast.iter().enumerate() {
                let mut want = DdC { re: Dd::ZERO, im: Dd::ZERO };
                for (j, &xj) in x.iter().enumerate() {
                    let w = root_dd(j * k % n, n);
                    want = dc_add(want, xj.mul(if inv { dc_conj(w) } else { w }));
                }
                let e = dc_sub(got, want);
                assert!(dc_abs(e) < 1e-28 * n as f64, "dd DFT of {n} at {k}: {}", dc_abs(e));
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Kernel tightness: the real cores in `f64` against their exact DFTs
// -----------------------------------------------------------------------------

#[test]
fn test_cores_stay_within_their_constants() {
    use crate::simd::cap_lanes;
    cap_lanes(usize::MAX);
    let mut rng = StdRng::seed_from_u64(13);
    let derived = derived_core_constants();
    for (r, ef, eb, kf, kb) in derived {
        for inv in [false, true] {
            Tracked::reset();
            let f = if inv {
                core_dft(r, &apply_core::<Tracked, FftBackward>(r, &tracked_inputs(r)))
            } else {
                core_dft(r, &apply_core::<Tracked, FftForward>(r, &tracked_inputs(r)))
            };
            let (eta, kappa) = if inv { (eb, kb) } else { (ef, kf) };
            // Observed `(eta, kappa)` ratios for one input.
            let measure = |x: &[Complex]| -> (f64, f64) {
                let lanes: Vec<(f64, f64)> = x.iter().map(|z| (z.re, z.im)).collect();
                let y = if inv { apply_core::<f64, FftBackward>(r, &lanes) } else { apply_core::<f64, FftForward>(r, &lanes) };
                let (mut e2, mut einf) = (0.0f64, 0.0f64);
                for (j, &(yr, yi)) in y.iter().enumerate() {
                    let mut want = DdC { re: Dd::ZERO, im: Dd::ZERO };
                    for (i, &xi) in x.iter().enumerate() {
                        want = dc_add(want, ddc(xi).mul(f[j][i]));
                    }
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
                // Hill-climb on the 2-norm ratio.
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

// -----------------------------------------------------------------------------
// Whole transforms against the stage sums of `bound.rs`
// -----------------------------------------------------------------------------

// Transform inputs: max-modulus random phases, digit-like integers, single tones (forward maps
// each to one bin) at stage-structured frequencies, and a square wave.
fn transform_inputs(n: usize, rng: &mut StdRng) -> Vec<Vec<Complex>> {
    let a = 32_768.0;
    let tone = |f: usize| -> Vec<Complex> {
        (0..n).map(|j| { let w = root_dd(f * j % n, n).round(); Complex::new(a * w.re, -a * w.im) }).collect()
    };
    let mut v = vec![
        (0..n).map(|_| { let t: f64 = rng.gen_range(0.0..core::f64::consts::TAU); Complex::new(a * t.cos(), a * t.sin()) }).collect(),
        (0..n).map(|_| Complex::new(rng.gen_range(-32768i32..32768) as f64, rng.gen_range(-32768i32..32768) as f64)).collect(),
        (0..n).map(|j| { let s = if (4 * j / n.max(4)).is_multiple_of(2) { a } else { -a }; Complex::new(s, -s) }).collect(),
    ];
    let odd = n >> n.trailing_zeros();
    for f in [0, n / 2, n / 4 + 1, n / odd.max(3) + 1, rng.gen_range(0..n)] {
        v.push(tone(f));
    }
    v
}

#[test]
fn test_transforms_stay_within_their_bounds() {
    use crate::dev::{fft_natural_order, fft_transform_order, transform};
    use crate::simd::cap_lanes;
    use crate::twiddles::SliceFftTwiddles;
    use crate::Tuning;
    let mut rng = StdRng::seed_from_u64(17);
    let (mut worst_f, mut worst_f_inf, mut worst_b) = (0.0f64, 0.0f64, 0.0f64);
    for n in all_sizes_up_to(if RELEASE { 1 << 13 } else { 1 << 7 }) {
        let (rho_f, rho_b) = crate::bound::transform_rhos(n);
        let mut buf = vec![Complex::ZERO; crate::size::fft_table_points(n)];
        let tw = SliceFftTwiddles::build(n, &mut buf);
        for x in transform_inputs(n, &mut rng) {
            let xd: Vec<DdC> = x.iter().map(|&z| ddc(z)).collect();
            let (fwd, bwd) = (dd_dft(&xd, false), dd_dft(&xd, true));
            let n2 = x.iter().map(|z| z.re * z.re + z.im * z.im).sum::<f64>().sqrt();
            let n1: f64 = x.iter().map(|z| z.re.hypot(z.im)).sum();
            for cap in [1, usize::MAX] {
                cap_lanes(cap);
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
                    assert!(
                        rf <= 1.0 && rfi <= 1.0 && rb <= 1.0,
                        "n={n}, {cap} lanes, leaf_log {leaf}: fwd2 {rf}, fwd_inf {rfi}, bwd {rb} of the bound"
                    );
                    worst_f = worst_f.max(rf);
                    worst_f_inf = worst_f_inf.max(rfi);
                    worst_b = worst_b.max(rb);
                }
            }
        }
    }
    cap_lanes(usize::MAX);
    println!("transforms: worst forward2 {worst_f:.4}, forward_inf {worst_f_inf:.4}, backward {worst_b:.4} of their bounds");
}

// Zero-padded forward kernels are bit-identical to the full ones on zero upper inputs.
#[test]
fn test_zero_padded_forward_is_bit_identical() {
    use crate::simd::cap_lanes;
    use crate::transform::{core_2, transform_with_tables_fwd_zp, StageTables};
    use crate::twiddles::{SliceFftTwiddles, Tables};
    use crate::Tuning;
    let mut rng = StdRng::seed_from_u64(19);
    for n in all_sizes_up_to(if RELEASE { 1 << 13 } else { 1 << 8 }) {
        if n <= 1 {
            continue;
        }
        let mut buf = vec![Complex::ZERO; crate::size::fft_table_points(n)];
        let tw = SliceFftTwiddles::build(n, &mut buf);
        let cutoff = if n.is_power_of_two() { n / 2 } else { StageTables::of(n, &tw).zp_cutoff() };
        if n.is_power_of_two() && !(n >= 64 || (n >= 16 && !n.trailing_zeros().is_multiple_of(2))) {
            continue;
        }
        let mut x = vec![Complex::ZERO; n];
        for z in &mut x[..cutoff] {
            *z = Complex::new(rng.gen_range(-32768i32..32768) as f64, rng.gen_range(-32768i32..32768) as f64);
        }
        for cap in [1, usize::MAX] {
            cap_lanes(cap);
            let t = Tuning::default();
            let run = |zp: bool| {
                let mut y = x.clone();
                if n.is_power_of_two() {
                    core_2::<FftForward>(&mut y, tw.top_rad2(), tw.core_even(), &t, zp);
                } else {
                    transform_with_tables_fwd_zp(&mut y, &StageTables::of(n, &tw), &t, zp);
                }
                y.iter().map(|z| (z.re.to_bits(), z.im.to_bits())).collect::<Vec<_>>()
            };
            assert!(run(true) == run(false), "zero-padded forward differs at n={n} with {cap} lanes");
        }
    }
    cap_lanes(usize::MAX);
}

// -----------------------------------------------------------------------------
// Recombination against `MU`
// -----------------------------------------------------------------------------

#[test]
fn test_mu_covers_its_derivation() {
    use crate::bound::{BETA_W, MU};
    let (r2, r5, bw) = (2f64.sqrt(), 5f64.sqrt(), BETA_W as f64 / 65_536.0);
    let mul = spectral_2x2(2.0 * r2 + 5.0, 2.0 * r2 + 5.0, 4.0 * r2 + 2.0, 6.0 * r2 + 2.0 + bw) / 2.0;
    let (a, b, d) = (r5 + 5.0, 3.0 * r2 + 2.0, r5 + 4.0 * r2 + 2.0 + bw);
    let sqr = (a + d + ((a - d).powi(2) + 4.0 * b * b).sqrt()) / 4.0;
    let need = mul.max(sqr).max(r2) * (1.0 + 1e-9);
    assert!(MU as f64 / 65_536.0 >= need, "MU {} below its derivation {need}", MU as f64 / 65_536.0);
    assert!((MU as f64 / 65_536.0) < need + 1e-4, "MU is loose");
}

// `Phi(Za, Zb)` in natural order and double-double (see `bound.rs` step 2).
fn dd_recombine(za: &[DdC], zb: &[DdC]) -> Vec<DdC> {
    let m = za.len();
    (0..m)
        .map(|k| {
            let mk = (m - k) % m;
            let ea = dc_add(za[k], dc_conj(za[mk]));
            let oa = dc_neg_i(dc_sub(za[k], dc_conj(za[mk])));
            let eb = dc_add(zb[k], dc_conj(zb[mk]));
            let ob = dc_neg_i(dc_sub(zb[k], dc_conj(zb[mk])));
            let ec = dc_add(ea.mul(eb), oa.mul(ob).mul(root_dd(k, m)));
            let oc = dc_add(ea.mul(ob), oa.mul(eb));
            dc_add(ec, dc_i(oc))
        })
        .collect()
}

#[test]
fn test_recombination_stays_within_mu() {
    use crate::dev::{fft_natural_order, fft_transform_order};
    use crate::product::recombine;
    use crate::simd::cap_lanes;
    use crate::size::product_table_words;
    use crate::twiddles::{exact_roots, ProductLent};
    use crate::Tuning;
    let mu = crate::bound::MU as f64 / 65_536.0 * U;
    let t = Tuning::default();
    let mut rng = StdRng::seed_from_u64(23);
    let mut worst = 0.0f64;
    for m in sizes_up_to(if RELEASE { 1 << 14 } else { 1 << 8 }) {
        let mut words = vec![0u64; product_table_words(2 * m).unwrap()];
        let lent = ProductLent::build(2 * m, &mut words);
        let roots = exact_roots(&lent.complex, m);
        let spectrum = |rng: &mut StdRng, kind: usize| -> Vec<Complex> {
            (0..m)
                .map(|k| match kind {
                    0 => Complex::new(rng.gen_range(-1.0..1.0), rng.gen_range(-1.0..1.0)),
                    1 => {
                        let t: f64 = rng.gen_range(0.0..core::f64::consts::TAU);
                        Complex::new(t.cos(), t.sin())
                    }
                    // Mass on few mirror pairs, as tones give.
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
                let mut want = dd_recombine(&nat_a, &nat_b);
                fft_transform_order(&mut want, &t);
                let norm = |z: &[Complex]| z.iter().map(|c| c.re * c.re + c.im * c.im).sum::<f64>().sqrt();
                let allowed = 8.0 * mu * norm(&za) * norm(&zb);
                for cap in [1, usize::MAX] {
                    cap_lanes(cap);
                    let mut got = za.clone();
                    if sqr {
                        recombine::<true>(&mut got, &[], lent.recombine, roots);
                    } else {
                        recombine::<false>(&mut got, &zb, lent.recombine, roots);
                    }
                    let e1: f64 = got.iter().zip(&want).map(|(&g, &w)| dc_dist(g, w)).sum();
                    let ratio = e1 / allowed;
                    assert!(ratio <= 1.0, "recombination at m={m} (sqr {sqr}, {}): {ratio} of 8 mu |Za| |Zb|", backend(cap));
                    worst = worst.max(ratio);
                }
            }
        }
    }
    cap_lanes(usize::MAX);
    println!("recombination: worst {worst:.4} of 8 mu |Za| |Zb|");
}

// -----------------------------------------------------------------------------
// End to end: adversarial products at the proven boundary
// -----------------------------------------------------------------------------

/// Limbs whose balanced 16-bit digits are `d` (`4 l` of them, low first; the top one positive,
/// below `2^16`).
pub(crate) fn limbs_from_digits(d: &[i32]) -> Vec<u64> {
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

// Adversarial digit families of `4 l` digits for a transform of `2 m` digits.
fn digit_families(l: usize, m: usize, rng: &mut StdRng) -> Vec<(String, Vec<i32>)> {
    let n = 4 * l;
    let dn = 2 * m;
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
        let wave = (0..n).map(|i| sign(root_dd(f * i % dn, dn).re.hi >= 0.0)).collect();
        fams.push((format!("square wave {f}/{dn}"), wave));
    }
    for (_, d) in &mut fams {
        d[n - 1] = MAX;
    }
    let mut lifted: Vec<i32> = (0..n).map(|_| sign(rng.gen())).collect();
    lifted[n - 1] = 65_535;
    fams.push(("lifted top".into(), lifted));
    fams
}

// `x mod (2^61 - 1)` of limbs.
fn mod_m61(x: &[u64]) -> u128 {
    const P: u128 = (1 << 61) - 1;
    x.iter().rev().fold(0u128, |acc, &limb| (acc * ((1u128 << 64) % P) + limb as u128 % P) % P)
}

struct Probe {
    worst: f64,
    at: String,
}

impl Probe {
    // Multiply (or square) on `plan`; assert the exact product and the bound on actual norms.
    fn run(&mut self, plan: &crate::Product<'_>, da: &[i32], db: Option<&[i32]>, full_check: bool, what: &str) {
        use crate::dev::product_raw;
        let a = limbs_from_digits(da);
        let b = db.map(limbs_from_digits);
        let nb = b.as_ref().map_or(a.len(), |b| b.len());
        let mut scratch = vec![0u64; plan.scratch_len()];
        let mut out = vec![0u64; a.len() + nb];
        let (top, err) = product_raw(plan, &a, b.as_deref(), &mut out, &mut scratch);
        assert_eq!(top, 0);
        let bb = b.as_deref().unwrap_or(&a);
        if full_check {
            assert!(out == crate::tests::schoolbook(&a, bb), "{what}: wrong product");
        } else {
            const P: u128 = (1 << 61) - 1;
            assert_eq!(mod_m61(&out), mod_m61(&a) * mod_m61(bb) % P, "{what}: wrong product");
        }
        let norm = |d: &[i32]| d.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
        let bound = crate::bound::error_bound(plan.digits() / 2, norm(da) * norm(db.unwrap_or(da)) * (1.0 + 1e-12));
        let ratio = err / bound;
        assert!(ratio <= 1.0, "{what}: error {err} exceeds the bound {bound}");
        if ratio > self.worst {
            self.worst = ratio;
            self.at = what.to_string();
        }
    }
}

// A boundary `lb` for `la`: `(la, lb)` is guaranteed exact on some plan and `(la, lb + 1)` is
// not (doubling, then bisection). The guarantee need not be monotone in `lb`, so this is a
// boundary, not the last one.
fn max_guaranteed(la: usize) -> usize {
    max_where(|lb| crate::bound::find_product_digits_within(la, lb, false).is_some())
}

// The same boundary for `Product::new`, which also takes pairs into their checked range.
fn max_accepted(la: usize) -> usize {
    use crate::{Product, Tuning};
    max_where(|lb| Product::new(la, lb, &Tuning::default()).is_ok())
}

fn max_where(ok: impl Fn(usize) -> bool) -> usize {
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
    use crate::simd::cap_lanes;
    use crate::{Product, Tuning};
    let t = Tuning::default();
    let mut rng = StdRng::seed_from_u64(29);
    let mut probe = Probe { worst: 0.0, at: String::new() };
    // The largest accepted square for each odd part, and lopsided pairs at a boundary.
    let squares: &[usize] = if RELEASE { &[4096, 3072, 2560, 3584, 2304, 3823, 2688, 3200, 3456, 2880] } else { &[48, 100] };
    let lopsided: Vec<(usize, usize)> =
        if RELEASE { [64, 512, 2048].iter().map(|&la| (la, max_guaranteed(la))).collect() } else { vec![(5, 90)] };
    for &l in squares {
        let plan = Product::new(l, l, &t).unwrap();
        let m = plan.digits() / 2;
        for (name, d) in digit_families(l, m, &mut rng) {
            let mut rev: Vec<i32> = d.iter().rev().cloned().collect();
            *rev.last_mut().unwrap() = MAX;
            for cap in [1, usize::MAX] {
                cap_lanes(cap);
                let full = cap == usize::MAX && name == "random signs";
                let on = backend(cap);
                probe.run(&plan, &d, None, full, &format!("{l}^2 {name} ({on})"));
                probe.run(&plan, &d, Some(&d), false, &format!("{l} x {l} {name} times itself ({on})"));
                probe.run(&plan, &d, Some(&rev), false, &format!("{l} x {l} {name} times its reverse ({on})"));
            }
        }
    }
    for &(la, lb) in &lopsided {
        let plan = Product::new(la, lb, &t).unwrap();
        let m = plan.digits() / 2;
        let fa = digit_families(la, m, &mut rng);
        let fb = digit_families(lb, m, &mut rng);
        for ((na, da), (_, db)) in fa.iter().zip(&fb) {
            for cap in [1, usize::MAX] {
                cap_lanes(cap);
                probe.run(&plan, da, Some(db), false, &format!("{la} x {lb} {na} ({})", backend(cap)));
            }
        }
    }
    cap_lanes(usize::MAX);
    println!("products: worst {:.4} of the bound ({})", probe.worst, probe.at);
}

// Greedy sign flips that raise a square's observed error, checked against the bound throughout.
#[test]
fn test_hill_climbed_products_stay_within_the_bound() {
    use crate::dev::product_raw;
    use crate::{Product, Tuning};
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
    let mut probe = Probe { worst: 0.0, at: String::new() };
    probe.run(&plan, &d, None, true, "hill-climbed square");
    println!("hill-climbed {l}^2: error {best:.4}, {:.4} of the bound", probe.worst);
}

// -----------------------------------------------------------------------------
// The plan boundary
// -----------------------------------------------------------------------------

#[test]
fn test_plans_stop_at_the_proven_boundary() {
    use crate::bound::{find_product_digits_within, max_checked_norm_product, max_norm_product, norm_product};
    use crate::bound::{MAX_CHECKED_SQUARE_LIMBS, MAX_SQUARE_LIMBS};
    use crate::{FftError, Product, Tuning};
    let t = Tuning::default();
    // Squares are guaranteed exact up to 4096 limbs, and taken into the checked range after.
    assert!(find_product_digits_within(MAX_SQUARE_LIMBS, MAX_SQUARE_LIMBS, false).is_some());
    let max = MAX_CHECKED_SQUARE_LIMBS;
    for l in MAX_SQUARE_LIMBS + 1..=if RELEASE { max } else { MAX_SQUARE_LIMBS + 64 } {
        assert_eq!(find_product_digits_within(l, l, false), None, "square of {l} guaranteed");
        let digits = Product::new(l, l, &t).unwrap().digits();
        assert_eq!(Some(digits), find_product_digits_within(l, l, true), "square of {l}");
    }
    assert!(Product::new(max, max, &t).is_ok());
    let words = Product::table_len(max, max, &t).unwrap();
    let mut tables = vec![0u64; words];
    assert!(Product::new_in(max, max, &mut tables, &t).is_ok());
    for l in max + 1..=if RELEASE { 4 * max } else { max + 64 } {
        let want = Err(FftError::Imprecise { len_a: l, len_b: l });
        assert_eq!(Product::new(l, l, &t).map(|_| ()), want, "square of {l}");
        assert_eq!(Product::table_len(l, l, &t).map(|_| ()), want, "table_len of {l}");
        assert_eq!(Product::new_in(l, l, &mut tables, &t).map(|_| ()), want, "new_in of {l}");
    }
    // The largest checked square runs on `2^17` digits, which hold 16,384-limb squares by length
    // but not by norm.
    let plan = Product::new(max, max, &t).unwrap();
    assert_eq!(plan.digits(), 131_072);
    assert!(plan.takes(max, max) && plan.takes(1, 32_767) && !plan.takes(max + 1, max + 1) && !plan.takes(16_384, 16_384));
    // `m = 15 * 2^10`: lengths fit 3840-limb squares. The guarantee stops at 3823, and the checked
    // range covers the rest.
    let plan = Product::new(3823, 3823, &t).unwrap();
    assert_eq!(plan.digits(), 30_720);
    assert!(norm_product(3823, 3823) <= max_norm_product(30_720) && norm_product(3824, 3824) > max_norm_product(30_720));
    assert!(plan.takes(3840, 3840) && plan.takes(1, 7679) && !plan.takes(3840, 3841) && !plan.takes(1, 7680));
    // A 3824-limb square moves up to the next size that guarantees it (`2^15` digits) rather than
    // being checked on the least size.
    assert_eq!(Product::new(3824, 3824, &t).unwrap().digits(), 32_768);
    // Lopsided products reach far: the bound scales with `sqrt(len_a len_b)`.
    let reach = |la, lb| find_product_digits_within(la, lb, false).is_some();
    assert!(max_guaranteed(64) > 150_000 && reach(1000, 15_000) && reach(100, 120_000));
    assert!(max_accepted(64) > 2_000_000 && Product::new(1000, 160_000, &t).is_ok());
    // A plan is on the least size whenever that size guarantees the product, then on the least
    // size that does; failing both, on the least size that checks it, or refused.
    let mut rng = StdRng::seed_from_u64(37);
    for _ in 0..if RELEASE { 20_000 } else { 500 } {
        let top = if rng.gen() { 20_000 } else { 2_000_000 };
        let (la, lb) = (rng.gen_range(1..20_000), rng.gen_range(1..top));
        let least = crate::size::find_product_digits(4 * (la + lb)).unwrap();
        let p = norm_product(la, lb);
        let guaranteed = find_product_digits_within(la, lb, false);
        match Product::new(la, lb, &t) {
            Ok(plan) if p <= max_norm_product(least) => assert_eq!(plan.digits(), least),
            Ok(plan) if guaranteed.is_some() => {
                assert!(Some(plan.digits()) == guaranteed && plan.digits() > least && p <= max_norm_product(plan.digits()))
            }
            Ok(plan) => {
                assert!(plan.digits() >= least && p <= max_checked_norm_product(plan.digits()));
                assert!(plan.digits() == least || p > max_checked_norm_product(least));
            }
            Err(e) => assert!(e == FftError::Imprecise { len_a: la, len_b: lb } && p > max_checked_norm_product(least)),
        }
    }
    let e = FftError::Imprecise { len_a: 15_810, len_b: 15_810 };
    assert!(e.to_string().contains("15810") && e.to_string().contains("NTT"));
    let e = FftError::Unproven { len_a: 9000, len_b: 8000 };
    assert!(e.to_string().contains("9000") && e.to_string().contains("8000") && e.to_string().contains("NTT"));
}

// WASI aborts on panic, so `should_panic` tests stay native (as in `tests.rs`).
#[cfg(not(target_arch = "wasm32"))]
#[test]
#[should_panic(expected = "does not take")]
fn test_products_past_the_bound_panic() {
    use crate::bound::MAX_CHECKED_SQUARE_LIMBS;
    use crate::{Product, Tuning};
    let plan = Product::new(MAX_CHECKED_SQUARE_LIMBS, MAX_CHECKED_SQUARE_LIMBS, &Tuning::default()).unwrap();
    // Within the plan's `2^17` digits by length, past its checked range by norm.
    let l = MAX_CHECKED_SQUARE_LIMBS + 1;
    let a = vec![u64::MAX; l];
    let mut out = vec![0u64; 2 * l];
    let mut scratch = vec![0u64; plan.scratch_len()];
    let _ = plan.sqr(&a, &mut out, &mut scratch);
}

// -----------------------------------------------------------------------------
// The checked range
// -----------------------------------------------------------------------------

fn random_limbs(n: usize, rng: &mut StdRng) -> Vec<u64> {
    let mut x: Vec<u64> = (0..n).map(|_| rng.gen()).collect();
    x[n - 1] |= 1;
    x
}

// Random operands past the guarantee prove their own products, exact, on every backend.
#[test]
fn test_checked_products_of_random_operands() {
    use crate::bound::MAX_CHECKED_SQUARE_LIMBS;
    use crate::simd::cap_lanes;
    use crate::{Product, Tuning};
    let t = Tuning::default();
    let mut rng = StdRng::seed_from_u64(41);
    let mut shapes: Vec<(usize, usize)> = if RELEASE {
        [4097, 6000, 8192, 12_288, MAX_CHECKED_SQUARE_LIMBS].iter().map(|&l| (l, l)).collect()
    } else {
        vec![(4097, 4097)]
    };
    if RELEASE {
        shapes.extend([1000, 4096, 8192].iter().map(|&la| (la, max_accepted(la))));
    }
    for (la, lb) in shapes {
        let plan = Product::new(la, lb, &t).unwrap();
        assert!(crate::bound::norm_product(la, lb) > crate::bound::max_norm_product(plan.digits()), "{la} x {lb} is guaranteed");
        let (a, b) = (random_limbs(la, &mut rng), random_limbs(lb, &mut rng));
        let mut runs = vec![(Some(b.as_slice()), crate::tests::schoolbook(&a, &b))];
        if la == lb {
            runs.push((None, crate::tests::schoolbook(&a, &a)));
        }
        let mut scratch = vec![0u64; plan.scratch_len()];
        for (b, want) in &runs {
            let mut out = vec![0u64; la + lb];
            for cap in [1, usize::MAX] {
                cap_lanes(cap);
                out.fill(0);
                let top = match b {
                    Some(b) => plan.mul(&a, b, &mut out, &mut scratch),
                    None => plan.sqr(&a, &mut out, &mut scratch),
                };
                let what = format!("{la} x {lb} {} ({})", if b.is_some() { "mul" } else { "sqr" }, backend(cap));
                assert_eq!(top, Ok(0), "{what}");
                assert!(out == *want, "{what}: wrong product");
            }
        }
    }
    cap_lanes(usize::MAX);
}

// Operands of large balanced digits past the guarantee. A bound of at least 1 returns `Unproven`
// before any transform. Between 1/2 and 1 the call succeeds exactly when `bound + distance < 1`,
// and is then exact; when it fails, the product is still exact (a false negative).
#[test]
fn test_checked_products_of_large_digits() {
    use crate::bound::operand_bound;
    use crate::dev::product_raw;
    use crate::simd::cap_lanes;
    use crate::{FftError, Product, Tuning};
    const P: u128 = (1 << 61) - 1;
    // `2^16` digits, a power of two: `product_raw`'s distance is then the check's, over the same
    // coefficients.
    let l = 8192;
    let plan = Product::new(l, l, &Tuning::default()).unwrap();
    let m = plan.digits() / 2;
    assert_eq!(plan.digits(), 1 << 16);
    let mut rng = StdRng::seed_from_u64(43);
    let mut d: Vec<i32> = (0..4 * l).map(|_| if rng.gen() { MAX } else { -MAX - 1 }).collect();
    d[4 * l - 1] = MAX;
    let sq = |d: &[i32]| d.iter().map(|&x| (x as i64 * x as i64) as u128).sum::<u128>();
    let mut scratch = vec![0u64; plan.scratch_len()];

    // Every digit at full size: the bound passes 1 and the call returns before writing `out`.
    let a = limbs_from_digits(&d);
    assert!(operand_bound(m, sq(&d), sq(&d)) >= 1.0);
    let unproven = Err(FftError::Unproven { len_a: l, len_b: l });
    for cap in [1, usize::MAX] {
        cap_lanes(cap);
        let mut out = vec![7u64; 2 * l];
        assert_eq!(plan.sqr(&a, &mut out, &mut scratch), unproven);
        assert_eq!(plan.mul(&a, &a, &mut out, &mut scratch), unproven);
        assert!(out.iter().all(|&x| x == 7), "an early `Unproven` wrote to `out`");
        // With a random operand the bound is on both norms, and comes back under 1.
        let b = random_limbs(l, &mut rng);
        assert_eq!(plan.mul(&a, &b, &mut out, &mut scratch), Ok(0));
        assert_eq!(mod_m61(&out), mod_m61(&a) * mod_m61(&b) % P);
    }

    // Zero the lowest digits to put the bound just under each target, then compare the verdict
    // with the rounding distance `product_raw` measures.
    let (mut proven, mut false_negatives) = (0, 0);
    for target in [0.55, 0.8, 0.95, 0.99, 0.995, 0.999, 0.9999, 0.99999] {
        let mut zeroed = 0;
        let mut norm = sq(&d);
        while operand_bound(m, norm, norm) >= target {
            norm -= (d[zeroed] as i64 * d[zeroed] as i64) as u128;
            zeroed += 1;
        }
        let mut e = d.clone();
        e[..zeroed].fill(0);
        let bound = operand_bound(m, norm, norm);
        assert!(bound >= 0.5 && bound < target);
        let a = limbs_from_digits(&e);
        let want = if RELEASE { Some(crate::tests::schoolbook(&a, &a)) } else { None };
        let correct = |out: &[u64]| match &want {
            Some(want) => out == want.as_slice(),
            None => mod_m61(out) == mod_m61(&a) * mod_m61(&a) % P,
        };
        for cap in [1, usize::MAX] {
            cap_lanes(cap);
            let mut out = vec![0u64; 2 * l];
            let (_, dist) = product_raw(&plan, &a, None, &mut out, &mut scratch);
            assert!(correct(&out), "bound {bound}: wrong product");
            let got = plan.sqr(&a, &mut out, &mut scratch);
            let what = format!("bound {bound:.6}, distance {dist:.6} ({})", backend(cap));
            if bound + dist < 1.0 {
                assert_eq!(got, Ok(0), "{what}");
                assert!(correct(&out), "{what}: wrong product");
                proven += 1;
            } else {
                assert_eq!(got, unproven, "{what}");
                false_negatives += 1;
            }
        }
    }
    cap_lanes(usize::MAX);
    println!("checked range: {proven} proven by rounding, {false_negatives} false negatives");
    assert!(proven > 0 && false_negatives > 0, "both outcomes of the check are exercised");
}

// The digit norm is exact past `2^53`, on every backend, and reads only the operand's digits.
#[test]
fn test_digit_norms_are_exact() {
    use crate::simd::cap_lanes;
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
    for cap in [1, usize::MAX] {
        cap_lanes(cap);
        assert_eq!(crate::product::digit_norm_sq(&z, limbs), want, "{}", backend(cap));
    }
    cap_lanes(usize::MAX);
    assert!(!RELEASE || want > 1 << 53);
}

// -----------------------------------------------------------------------------
// Spectrum exactness proof conformance (Tier 1 + Tier 2)
// -----------------------------------------------------------------------------

#[test]
fn test_spectrum_constants_cover_derivations() {
    use crate::bound::{
        BETA, BETA_W, CMADD_ACC, CMADD_TERM, CSQR_GAMMA, GAMMA, MUL_SHIFT_ACC_TERM, MUL_SHIFT_FRESH,
        PLAIN_MUL_GEN_ACC, PLAIN_MUL_GEN_FRESH, PLAIN_SQR_GEN_ACC, PLAIN_SQR_GEN_FRESH, SHIFT_ACC_TERM,
        SHIFT_FRESH, SQR_SHIFT_ACC_TERM, SQR_SHIFT_FRESH,
    };
    let to_u = |units: u64| units as f64 / 65_536.0;
    let beta = 2f64.sqrt() / 2.0 + 2f64.powi(-30);
    let gamma = 1.0 + 2f64.sqrt() * (1.0 + U);
    let beta_w = 2.0 * beta + beta * beta * U + gamma * (1.0 + beta * U).powi(2);
    let csqr_g = 5f64.sqrt();
    let cmadd_acc = 2.0 + U;
    let cmadd_xw = 1.0 + 5f64.sqrt() * (1.0 + 2.0 * U);
    let cadd_cmul = gamma + 1.0 + gamma * U;
    let cmadd_term = cmadd_xw.max(cadd_cmul);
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
    ];
    for (name, committed, derived) in checks {
        let got = to_u(committed);
        assert!(got >= derived, "{name}: committed {got:.9}u below derived {derived:.9}u");
        assert!(got < derived + 1e-3, "{name}: committed {got:.9}u loose vs derived {derived:.9}u");
    }
}

#[test]
fn test_twist_roots_within_beta_w_and_bit_identical() {
    use crate::bound::BETA_W;
    use crate::simd::cap_lanes;
    use crate::spectrum::twist_factors_for_test;
    use crate::transform::frequency;

    let hp = fx_half_pi();
    let limit = BETA_W as f64 / 65_536.0 * U;
    let mut worst = 0.0f64;
    let sizes: Vec<usize> = if RELEASE {
        all_sizes_up_to(1 << 12)
    } else {
        vec![1, 2, 3, 5, 7, 8, 9, 12, 15, 20, 21, 27, 45, 64, 192, 320, 512, 1024]
    };
    for &n in &sizes {
        let shifts = [1usize % n, (n / 3).max(1) % n, n.saturating_sub(1)];
        for &d in &shifts {
            if d == 0 {
                continue;
            }
            for &scale in &[1.0f64, -2.5] {
                let s = Dd { hi: scale, lo: 0.0 };
                for &twist_run in &[16usize, 256, 1024] {
                    for cap in [1, usize::MAX] {
                        cap_lanes(cap);
                        let got = twist_factors_for_test(n, d, scale, twist_run);
                        for (slot, &w) in got.iter().enumerate() {
                            let k = frequency(n, slot);
                            let e = ((d as u128 * k as u128) % n as u128) as usize;
                            let (sin_fx, cos_fx) = fx_sin_cos(e, n, hp);
                            let re_hi = fx_to_f64(cos_fx);
                            let im_hi = fx_to_f64(-sin_fx);
                            let ex_dd = DdC {
                                re: Dd { hi: re_hi, lo: fx_to_f64(cos_fx - fx_of(re_hi)) }.mul(s),
                                im: Dd { hi: im_hi, lo: fx_to_f64(-sin_fx - fx_of(im_hi)) }.mul(s),
                            };
                            let err = dc_dist(w, ex_dd) / (scale.abs() * limit);
                            assert!(
                                err <= 1.0,
                                "twist root n={n}, d={d}, slot={slot}, run={twist_run}, {}: {err} of BETA_W",
                                backend(cap)
                            );
                            worst = worst.max(err);
                        }
                    }
                }
            }
        }
    }
    cap_lanes(usize::MAX);
    println!("spectrum twist roots: worst {worst:.4} of BETA_W");
}

// Double-double linear/cyclic convolution reference.
fn dd_conv(a: &[DdC], b: &[DdC], cyclic: Option<usize>) -> Vec<DdC> {
    let len = cyclic.unwrap_or((a.len() + b.len()).saturating_sub(1));
    let mut out = vec![DdC { re: Dd::ZERO, im: Dd::ZERO }; len];
    for (i, &x) in a.iter().enumerate() {
        for (j, &y) in b.iter().enumerate() {
            let k = cyclic.map_or(i + j, |n| (i + j) % n);
            out[k] = dc_add(out[k], x.mul(y));
        }
    }
    out
}

#[test]
fn test_spectrum_error_bounds_hold_against_dd_reference() {
    use crate::simd::cap_lanes;
    use crate::{Shape, Sign, SpectrumPlan, Tuning};

    let mut rng = StdRng::seed_from_u64(91);
    let (mut worst_batch, mut worst_chain, mut worst_cancel, mut worst_cyc) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let sizes: Vec<usize> = if RELEASE {
        vec![3, 5, 7, 12, 20, 27, 45, 64, 96, 150, 256, 320]
    } else {
        vec![3, 5, 12, 27, 45, 64, 150]
    };

    for &span in &sizes {
        let la = (span / 3).max(1);
        let lb = (span / 4).max(1);
        let x: Vec<Complex> = (0..la).map(|_| Complex::new(rng.gen_range(-50.0..50.0), rng.gen_range(-50.0..50.0))).collect();
        let y: Vec<Complex> = (0..lb).map(|_| Complex::new(rng.gen_range(-50.0..50.0), rng.gen_range(-50.0..50.0))).collect();
        let xd: Vec<DdC> = x.iter().map(|&c| ddc(c)).collect();
        let yd: Vec<DdC> = y.iter().map(|&c| ddc(c)).collect();
        let shift = span.saturating_sub(2 * lb).min(span / 3);

        // Reference for: x*y - 2.5 * shift(y^2, shift) + 3.0 * shift(x, 1 if fits)
        let mut want = vec![DdC { re: Dd::ZERO, im: Dd::ZERO }; span];
        for (k, c) in dd_conv(&xd, &yd, None).into_iter().enumerate() {
            if k < span { want[k] = dc_add(want[k], c); }
        }
        let s25 = DdC { re: Dd { hi: -2.5, lo: 0.0 }, im: Dd::ZERO };
        for (k, c) in dd_conv(&yd, &yd, None).into_iter().enumerate() {
            if k + shift < span { want[k + shift] = dc_add(want[k + shift], c.mul(s25)); }
        }
        let sh_x = usize::from(la < span);
        let s3 = DdC { re: Dd { hi: 3.0, lo: 0.0 }, im: Dd::ZERO };
        for (k, &c) in xd.iter().enumerate() {
            if k + sh_x < span { want[k + sh_x] = dc_add(want[k + sh_x], c.mul(s3)); }
        }

        for cap in [1, usize::MAX] {
            cap_lanes(cap);
            for &twist_run in &[16usize, 256] {
                let t = Tuning::default().with_twist_run(twist_run);
                let plan = SpectrumPlan::new(Shape::Span { len: span }, &t).unwrap();
                let w = plan.spectrum_len();
                let mut store = vec![Complex::ZERO; 3 * w];
                let (s0, rest) = store.split_at_mut(w);
                let (s1, s2) = rest.split_at_mut(w);
                let (sx, sy) = (plan.forward(&x, s0), plan.forward(&y, s1));
                let mut sum = plan.zeroed(s2);
                sum.mul_add(&sx, &sy);
                sum.sqr_add_shifted(&sy, shift, 2.5, Sign::Minus);
                sum.add_shifted(&sx, sh_x, 3.0, Sign::Plus);
                let b = sum.error_bound();
                let mut out = vec![Complex::ZERO; span];
                plan.invert(sum, &mut out);
                let max_err = out.iter().zip(&want).map(|(&g, &w)| dc_dist(g, w)).fold(0.0, f64::max);
                assert!(max_err <= b, "batch span={span}: err {max_err:e} > bound {b:e}");
                if b > 0.0 {
                    worst_batch = worst_batch.max(max_err / b);
                }
            }
        }

        // Degree-4 chain: (x * y)^2 on Span
        let chain_len = 2 * (la + lb - 1) - 1;
        let xy = dd_conv(&xd, &yd, None);
        let want_chain = dd_conv(&xy, &xy, None);
        for cap in [1, usize::MAX] {
            cap_lanes(cap);
            let plan = SpectrumPlan::new(Shape::Span { len: chain_len }, &Tuning::default()).unwrap();
            let w = plan.spectrum_len();
            let (mut a, mut b_buf) = (vec![Complex::ZERO; w], vec![Complex::ZERO; w]);
            let mut s = plan.forward(&x, &mut a);
            let sy = plan.forward(&y, &mut b_buf);
            s.mul_assign(&sy);
            s.square();
            let bnd = s.error_bound();
            let mut out = vec![Complex::ZERO; chain_len];
            plan.invert(s, &mut out);
            let max_err = out.iter().zip(&want_chain).map(|(&g, &w)| dc_dist(g, w)).fold(0.0, f64::max);
            assert!(max_err <= bnd, "chain len={chain_len}: err {max_err:e} > bound {bnd:e}");
            if bnd > 0.0 {
                worst_chain = worst_chain.max(max_err / bnd);
            }
        }

        // Heavy cancellation: (x * y) - (x * y_perturbed) followed by multiply by y
        let mut y_pert = y.clone();
        y_pert[0].re += 1e-6;
        let ypd: Vec<DdC> = y_pert.iter().map(|&c| ddc(c)).collect();
        let diff_xy: Vec<DdC> = dd_conv(&xd, &yd, None)
            .into_iter()
            .zip(dd_conv(&xd, &ypd, None))
            .map(|(a, b)| dc_sub(a, b))
            .collect();
        let want_cancel = dd_conv(&diff_xy, &yd, None);
        let c_len = want_cancel.len();
        for cap in [1, usize::MAX] {
            cap_lanes(cap);
            let plan = SpectrumPlan::new(Shape::Span { len: c_len }, &Tuning::default()).unwrap();
            let w = plan.spectrum_len();
            let (mut s0, mut s1, mut s2, mut s3) = (
                vec![Complex::ZERO; w],
                vec![Complex::ZERO; w],
                vec![Complex::ZERO; w],
                vec![Complex::ZERO; w],
            );
            let sx = plan.forward(&x, &mut s0);
            let sy = plan.forward(&y, &mut s1);
            let syp = plan.forward(&y_pert, &mut s2);
            let mut acc = plan.zeroed(&mut s3);
            acc.mul_add(&sx, &sy);
            acc.mul_sub(&sx, &syp);
            acc.mul_assign(&sy);
            let bnd = acc.error_bound();
            let mut out = vec![Complex::ZERO; c_len];
            plan.invert(acc, &mut out);
            let max_err = out.iter().zip(&want_cancel).map(|(&g, &w)| dc_dist(g, w)).fold(0.0, f64::max);
            assert!(max_err <= bnd, "cancel len={c_len}: err {max_err:e} > bound {bnd:e}");
            if bnd > 0.0 {
                worst_cancel = worst_cancel.max(max_err / bnd);
            }
        }

        // Cyclic plan with wraparound, shift, and correlation (mul_conj_add)
        let n = SpectrumPlan::cyclic_len(span).unwrap();
        let mut want_cyc = dd_conv(&xd, &yd, Some(n));
        // Add x * conj(y) cyclically: c_corr[k] = sum_j x[j] * conj(y[(j - k) mod n])
        for (i, &xi) in xd.iter().enumerate() {
            for (j, &yj) in yd.iter().enumerate() {
                let k = (i + n - (j % n)) % n;
                want_cyc[k] = dc_add(want_cyc[k], xi.mul(dc_conj(yj)));
            }
        }
        for cap in [1, usize::MAX] {
            cap_lanes(cap);
            let plan = SpectrumPlan::new(Shape::Cyclic { n }, &Tuning::default()).unwrap();
            let w = plan.spectrum_len();
            let (mut s0, mut s1, mut s2) = (vec![Complex::ZERO; w], vec![Complex::ZERO; w], vec![Complex::ZERO; w]);
            let sx = plan.forward(&x, &mut s0);
            let sy = plan.forward(&y, &mut s1);
            let mut acc = plan.zeroed(&mut s2);
            acc.mul_add(&sx, &sy);
            acc.mul_conj_add(&sx, &sy);
            let bnd = acc.error_bound();
            let mut out = vec![Complex::ZERO; n];
            plan.invert(acc, &mut out);
            let max_err = out.iter().zip(&want_cyc).map(|(&g, &w)| dc_dist(g, w)).fold(0.0, f64::max);
            assert!(max_err <= bnd, "cyclic n={n}: err {max_err:e} > bound {bnd:e}");
            if bnd > 0.0 {
                worst_cyc = worst_cyc.max(max_err / bnd);
            }
        }
    }
    cap_lanes(usize::MAX);
    println!(
        "spectrum bounds: batch {worst_batch:.4}, chain {worst_chain:.4}, cancel {worst_cancel:.4}, cyclic {worst_cyc:.4}"
    );
}

#[test]
fn test_spectrum_exact_guaranteed_and_checked() {
    use crate::simd::cap_lanes;
    use crate::{FftError, Shape, Sign, SpectrumPlan, Tuning};

    let t = Tuning::default();
    let mut rng = StdRng::seed_from_u64(97);

    // 1. Guaranteed exact (B < 0.5): integer real (`invert_i64`), Gaussian integer (`invert_exact`),
    //    and middle-product band (`invert_band_i64` / `invert_band_exact`).
    {
        let (la, lb) = (180usize, 110usize);
        let a: Vec<i64> = (0..la).map(|_| rng.gen_range(-32_768..=32_767)).collect();
        let b: Vec<i64> = (0..lb).map(|_| rng.gen_range(-32_768..=32_767)).collect();
        let shift = 13usize;
        let span = (la + lb - 1).max(2 * lb - 1 + shift);
        let mut want = vec![0i128; span];
        for (i, &x) in a.iter().enumerate() {
            for (j, &y) in b.iter().enumerate() {
                want[i + j] += x as i128 * y as i128;
            }
        }
        for (i, &x) in b.iter().enumerate() {
            for (j, &y) in b.iter().enumerate() {
                want[i + j + shift] -= 3 * (x as i128 * y as i128);
            }
        }
        for (i, &x) in a.iter().enumerate() {
            want[i + 5] += 7 * x as i128;
        }
        let want_i64: Vec<i64> = want.into_iter().map(|v| i64::try_from(v).unwrap()).collect();

        for cap in [1, usize::MAX] {
            cap_lanes(cap);
            let plan = SpectrumPlan::new(Shape::Span { len: span }, &t).unwrap();
            let w = plan.spectrum_len();
            let (mut s0, mut s1, mut s2) = (vec![Complex::ZERO; w], vec![Complex::ZERO; w], vec![Complex::ZERO; w]);
            let sa = plan.forward_i64(&a, &mut s0);
            let sb = plan.forward_i64(&b, &mut s1);
            let mut acc = plan.zeroed(&mut s2);
            acc.mul_add(&sa, &sb);
            acc.sqr_add_shifted(&sb, shift, 3.0, Sign::Minus);
            acc.add_shifted(&sa, 5, 7.0, Sign::Plus);
            assert!(acc.is_exact_int() && acc.is_exact_real() && acc.error_bound() < 0.5);
            let mut out = vec![0i64; span];
            plan.invert_i64(acc, &mut out).unwrap();
            assert_eq!(out, want_i64);

            // Gaussian integers via `invert_exact` + refusal in `invert_i64`.
            let ga: Vec<Complex> = a.iter().enumerate().map(|(i, &v)| Complex::new(v as f64, ((i as i64) - 50) as f64)).collect();
            let gb: Vec<Complex> = b.iter().enumerate().map(|(i, &v)| Complex::new(v as f64, (20 - i as i64) as f64)).collect();
            let mut want_g = vec![(0i128, 0i128); la + lb - 1];
            for (i, x) in ga.iter().enumerate() {
                for (j, y) in gb.iter().enumerate() {
                    let (xr, xi, yr, yi) = (x.re as i128, x.im as i128, y.re as i128, y.im as i128);
                    want_g[i + j].0 += xr * yr - xi * yi;
                    want_g[i + j].1 += xr * yi + xi * yr;
                }
            }
            let gplan = SpectrumPlan::new(Shape::Linear { a: la, b: lb }, &t).unwrap();
            let gw = gplan.spectrum_len();
            let (mut g0, mut g1) = (vec![Complex::ZERO; gw], vec![Complex::ZERO; gw]);
            let mut gs = gplan.forward(&ga, &mut g0);
            let gsy = gplan.forward(&gb, &mut g1);
            gs.mul_assign(&gsy);
            assert!(gs.is_exact_int() && !gs.is_exact_real() && gs.error_bound() < 0.5);
            // Non-real spectrum rejected by `invert_i64` before touching `out`.
            let mut bad_i64 = vec![42i64; gplan.len()];
            let mut copy_buf = vec![Complex::ZERO; gw];
            let mut gs_copy = gplan.zeroed(&mut copy_buf);
            gs_copy.copy_from(&gs);
            assert_eq!(gplan.invert_i64(gs_copy, &mut bad_i64), Err(FftError::UnprovenSpectrum { len: gplan.len() }));
            assert!(bad_i64.iter().all(|&v| v == 42));

            let mut gout = vec![Complex::ZERO; gplan.len()];
            gplan.invert_exact(gs, &mut gout).unwrap();
            for (got, (wr, wi)) in gout.iter().zip(want_g) {
                assert_eq!((got.re as i128, got.im as i128), (wr, wi));
            }
        }
    }

    // 2. Checked range (0.5 <= B < 1.0) and early-exit rejection (B >= 1.0):
    //    Use a cyclic plan of size n = 256 with scaled integer entries to dial `error_bound()`
    //    cleanly through `[0.55, 0.999]` and `>= 1.0`, verifying zero false positives!
    {
        let n = 256usize;
        let plan = SpectrumPlan::new(Shape::Cyclic { n }, &t).unwrap();
        let w = plan.spectrum_len();
        let mut s_buf = vec![Complex::ZERO; w];
        // For `n = 256`, `K_mul ≈ 67 u`; squaring `n` entries of magnitude `M` has `||x||_2^2 = n M^2`,
        // so `B ≈ 67 * 2^-53 * 256 * M^2 ≈ 1.9e-12 * M^2`. Thus `M ≈ 6e5` puts `B` right in `(0.5, 1.0)`.
        let base_signs: Vec<i64> = (0..n).map(|_| if rng.gen() { 1 } else { -1 }).collect();
        let exact_cyc_sqr = |x: &[i64]| -> Vec<i64> {
            let mut want = vec![0i128; n];
            for i in 0..n {
                for j in 0..n {
                    want[(i + j) % n] += x[i] as i128 * x[j] as i128;
                }
            }
            want.into_iter().map(|v| i64::try_from(v).unwrap()).collect()
        };

        // Early exit (B >= 1.0): `out` must not be modified.
        let big: Vec<i64> = base_signs.iter().map(|&s| s * 900_000).collect();
        for cap in [1, usize::MAX] {
            cap_lanes(cap);
            let mut sp = plan.forward_i64(&big, &mut s_buf);
            sp.square();
            assert!(sp.error_bound() >= 1.0, "expected B >= 1.0, got {}", sp.error_bound());
            let mut out = vec![99i64; n];
            assert_eq!(plan.invert_i64(sp, &mut out), Err(FftError::UnprovenSpectrum { len: n }));
            assert!(out.iter().all(|&v| v == 99), "early UnprovenSpectrum wrote to out");
        }

        // Checked range `0.5 <= B < 1.0`: every `Ok(())` must match exact `i128` reference.
        let (mut proven, mut rejected) = (0usize, 0usize);
        for &mag in &[560_000i64, 620_000, 680_000, 710_000, 725_000, 730_000] {
            let x: Vec<i64> = base_signs.iter().map(|&s| s * mag).collect();
            let want = exact_cyc_sqr(&x);
            for cap in [1, usize::MAX] {
                cap_lanes(cap);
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
            }
        }
        assert!(proven > 0, "expected at least one checked spectrum proven exact (proven={proven}, rejected={rejected})");

        // Non-integer scale, `NaN`, and `|i64| > 2^53` all fail `invert_exact` / `invert_i64`.
        let small: Vec<i64> = vec![1, 2, 3, 4];
        let mut sp = plan.forward_i64(&small, &mut s_buf);
        sp.scale(1.5);
        assert!(!sp.is_exact_int());
        assert_eq!(plan.invert_i64(sp, &mut vec![0; n]), Err(FftError::UnprovenSpectrum { len: n }));

        let mut sp = plan.forward_i64(&small, &mut s_buf);
        sp.scale(f64::NAN);
        assert!(!sp.error_bound().is_finite());
        assert_eq!(plan.invert_exact(sp, &mut vec![Complex::ZERO; n]), Err(FftError::UnprovenSpectrum { len: n }));

        let huge_i64 = vec![(1i64 << 53) + 1];
        let sp = plan.forward_i64(&huge_i64, &mut s_buf);
        assert!(!sp.is_exact_int());
        assert_eq!(plan.invert_i64(sp, &mut vec![0; n]), Err(FftError::UnprovenSpectrum { len: n }));
    }

    cap_lanes(usize::MAX);
}
