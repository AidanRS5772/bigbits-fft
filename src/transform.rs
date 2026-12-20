//! In-place complex FFT kernels: up to three outer radix-3, radix-5 and radix-7 stages (odd parts
//! 3, 5, 7, 9, 15, 21, 25, 27, 45; two radix-3 stages run as one radix-9 sweep, `pass_9`) over a
//! power-of-two radix-4/radix-2 core with depth-first cache blocking.
//!
//! Forward is decimation-in-frequency (DIF) into stages' order; backward is its exact conjugate
//! transpose (DIT on the conjugate roots). Backward after forward is `n * x` in natural order with
//! no bit-reversal pass and no inverse table.

use super::par::{self, SendMutPtr, SendPtr, PAR_SLAB_ALIGN};
use super::simd::{ahead, by_arch, cadd, cmul, cmul_conj, cmul_pos_i, csub, Complex, Lanes, MAX_LANES};
use super::size::{size_parts, FFT_ODD_PARTS};
use super::twiddles::{stages, FftDir, FftTwiddles, MAX_STAGES};
use super::Tuning;

// --- Compile-time trig constants (full IEEE-754 precision) ---

pub(crate) const R3_S1: f64 = 0.866_025_403_784_438_6; // sin(2pi / 3)
pub(crate) const R5_C2: f64 = 0.559_016_994_374_947_5; // sqrt(5) / 4
pub(crate) const R5_S1: f64 = 0.951_056_516_295_153_5; // sin(2pi / 5)
pub(crate) const R5_S2: f64 = 0.587_785_252_292_473_1; // sin(4pi / 5)
pub(crate) const R7_C1: f64 = 0.623_489_801_858_733_5; // cos(2pi / 7)
pub(crate) const R7_C2: f64 = -0.222_520_933_956_314_4; // cos(4pi / 7)
pub(crate) const R7_C3: f64 = -0.900_968_867_902_419_1; // cos(6pi / 7)
pub(crate) const R7_S1: f64 = 0.781_831_482_468_029_8; // sin(2pi / 7)
pub(crate) const R7_S2: f64 = 0.974_927_912_181_823_6; // sin(4pi / 7)
pub(crate) const R7_S3: f64 = 0.433_883_739_117_558_1; // sin(6pi / 7)

// Narrow-layer compile-time roots: w_{2H}^j = e^(-2 pi i j / (2H)) for H = 2, 4, 8.
pub(crate) const SQRT1_2: f64 = core::f64::consts::FRAC_1_SQRT_2;
pub(crate) const ROOT4: [Complex; 2] = [Complex::new(1.0, 0.0), Complex::new(0.0, -1.0)];
pub(crate) const ROOT8: [Complex; 4] = [
    Complex::new(1.0, 0.0),
    Complex::new(SQRT1_2, -SQRT1_2),
    Complex::new(0.0, -1.0),
    Complex::new(-SQRT1_2, -SQRT1_2),
];
pub(crate) const COS_PI_8: f64 = 0.923_879_532_511_286_7;
pub(crate) const SIN_PI_8: f64 = 0.382_683_432_365_089_8;
pub(crate) const ROOT16: [Complex; 8] = [
    Complex::new(1.0, 0.0),
    Complex::new(COS_PI_8, -SIN_PI_8),
    Complex::new(SQRT1_2, -SQRT1_2),
    Complex::new(SIN_PI_8, -COS_PI_8),
    Complex::new(0.0, -1.0),
    Complex::new(-SIN_PI_8, -COS_PI_8),
    Complex::new(-SQRT1_2, -SQRT1_2),
    Complex::new(-COS_PI_8, -SIN_PI_8),
];

// Outermost stage radix: largest odd prime first (7, 5, 3), then the power-of-two core.
pub(crate) const fn fft_radix(n: usize) -> usize {
    if n.is_multiple_of(7) {
        7
    } else if n.is_multiple_of(5) {
        5
    } else if n.is_multiple_of(3) {
        3
    } else {
        2
    }
}

// Power-of-two forward zero-padding cutoff: `n / 2` where `core_2` uses a ZP top layer, else `0`.
pub(crate) const fn pow2_zp_cutoff(n: usize) -> usize {
    if n >= 64 || (n >= 16 && !n.trailing_zeros().is_multiple_of(2)) { n / 2 } else { 0 }
}

// --- Public (`dev`) complex transform & reordering tools ---

/// In-place complex FFT of `buf`: forward (`FftForward`) leaves `X[k] = sum x[j] w^(j k)` in
/// stages' order (`fft_natural_order` puts it in frequency order); backward (`FftBackward`) takes
/// stages' order and returns the scaled inverse (`1/n`).
pub fn fft<D: FftDir>(buf: &mut [Complex], tw: &impl FftTwiddles, tuning: &Tuning) {
    let budget = par::effective_threads(tuning);
    if !D::INV {
        transform_par::<D>(buf, tw, tuning, budget);
        return;
    }
    let n = buf.len();
    let want_enter = budget >= 2
        && (par::fft_workers(n, budget, tuning) >= 2 || par::linear_workers(n, budget, tuning) >= 2);
    par::enter(want_enter, || {
        transform_par::<D>(buf, tw, tuning, budget);
        scale_complex_slice_par(buf, tuning, budget);
    });
}

/// Unscaled in-place DIF/DIT transform network used directly by convolutions and spectra.
#[doc(hidden)]
pub fn transform<D: FftDir>(buf: &mut [Complex], tw: &impl FftTwiddles, tuning: &Tuning) {
    let budget = par::effective_threads(tuning);
    transform_par::<D>(buf, tw, tuning, budget);
}

pub(crate) fn transform_par<D: FftDir>(buf: &mut [Complex], tw: &impl FftTwiddles, tuning: &Tuning, budget: usize) {
    let n = buf.len();
    if n < 2 {
        return;
    }
    if n.is_power_of_two() {
        return core_2_par::<D>(buf, tw.top_rad2(), tw.core_even(), tuning, false, budget);
    }
    transform_with_tables_par::<D>(buf, &StageTables::of(n, tw), tuning, false, budget);
}

#[inline(always)]
unsafe fn scale_slice_inv_on<V: Lanes>(buf: &mut [Complex], inv_s: f64) {
    let ptr = buf.as_mut_ptr() as *mut f64;
    let len = buf.len() * 2;
    let inv = V::splat(inv_s);
    let step = 2 * V::N;
    let whole2 = len - len % step;
    let mut i = 0;
    while i < whole2 {
        V::load(ptr.add(i)).vmul(inv).store(ptr.add(i));
        V::load(ptr.add(i + V::N)).vmul(inv).store(ptr.add(i + V::N));
        i += step;
    }
    while i + V::N <= len {
        V::load(ptr.add(i)).vmul(inv).store(ptr.add(i));
        i += V::N;
    }
    while i < len {
        *ptr.add(i) *= inv_s;
        i += 1;
    }
}

by_arch!(fn scale_complex_slice_inv<>(buf: &mut [Complex], inv_s: f64) => scale_slice_inv_on);

fn scale_complex_slice_par(buf: &mut [Complex], t: &Tuning, budget: usize) {
    let n = buf.len();
    if n == 0 {
        return;
    }
    let inv_s = 1.0 / n as f64;
    let workers = par::linear_workers(n, budget, t);
    par::for_each_slab_mut(buf, PAR_SLAB_ALIGN, workers, |_, slice| {
        scale_complex_slice_inv(slice, inv_s);
    });
}

// --- Frequency mapping and in-place reordering (`fft_natural_order`, `FftSpectrum`) ---

/// The frequency `k` sitting at `slot` after a forward transform of `n` points.
pub(crate) const fn frequency(mut n: usize, mut slot: usize) -> usize {
    debug_assert!(slot < n);
    let (mut k, mut step) = (0, 1);
    while n > 1 {
        let radix = fft_radix(n);
        n /= radix;
        k += step * (slot / n);
        step *= radix;
        slot %= n;
    }
    k
}

// Two shifts so `bits == 0` stays well-defined on 32-bit and 64-bit targets.
#[inline(always)]
pub(crate) const fn turned_bits(q: usize, bits: u32) -> usize {
    q.reverse_bits() >> 1 >> (usize::BITS - 1 - bits)
}

// The largest odd part (`FFT_ODD_PARTS` ascends); the residue tables hold it in `u8`s.
pub(crate) const ODD_MAX: usize = FFT_ODD_PARTS[FFT_ODD_PARTS.len() - 1];
const _: () = {
    let mut part = 1;
    while part < FFT_ODD_PARTS.len() {
        assert!(FFT_ODD_PARTS[part - 1] < FFT_ODD_PARTS[part], "`FFT_ODD_PARTS` ascends");
        part += 1;
    }
    assert!(ODD_MAX <= u8::MAX as usize + 1);
};

// Per odd part in `FFT_ODD_PARTS`, the residue `k % odd` held by each block `0..odd` in stages' order.
pub(crate) const BLOCK_RESIDUES: [[u8; ODD_MAX]; FFT_ODD_PARTS.len()] = {
    let mut residues = [[0u8; ODD_MAX]; FFT_ODD_PARTS.len()];
    let mut part = 0;
    while part < FFT_ODD_PARTS.len() {
        let (odd, mut d) = (FFT_ODD_PARTS[part], 0);
        while d < odd {
            residues[part][d] = frequency(odd, d) as u8;
            d += 1;
        }
        part += 1;
    }
    residues
};

pub(crate) const RESIDUE_BLOCKS: [[u8; ODD_MAX]; FFT_ODD_PARTS.len()] = {
    let mut blocks = [[0u8; ODD_MAX]; FFT_ODD_PARTS.len()];
    let mut part = 0;
    while part < FFT_ODD_PARTS.len() {
        let (odd, mut d) = (FFT_ODD_PARTS[part], 0);
        while d < odd {
            blocks[part][BLOCK_RESIDUES[part][d] as usize] = d as u8;
            d += 1;
        }
        part += 1;
    }
    blocks
};

/// A forward transform's spectrum indexed by natural frequency `k` without reordering.
pub struct FftSpectrum<'a, T> {
    points: &'a [T],
    part: usize,
    bits: u32,
}

impl<'a, T> FftSpectrum<'a, T> {
    /// Wrap a forward transform's stages'-order output. Panics on an invalid length.
    pub fn new(points: &'a [T]) -> Self {
        let n = points.len();
        let Some((part, bits)) = size_parts(n.max(1)) else {
            panic!("{n} points are no transform's")
        };
        FftSpectrum { points, part, bits: bits as u32 }
    }

    /// The stages'-order slot holding frequency `k`.
    pub fn slot(&self, k: usize) -> usize {
        assert!(k < self.points.len(), "a transform of {} points has no frequency {k}", self.points.len());
        let odd = FFT_ODD_PARTS[self.part];
        let block = RESIDUE_BLOCKS[self.part][k % odd] as usize;
        (block << self.bits) + turned_bits(k / odd, self.bits)
    }
}

impl<T> core::ops::Index<usize> for FftSpectrum<'_, T> {
    type Output = T;
    fn index(&self, k: usize) -> &T {
        &self.points[self.slot(k)]
    }
}

/// Put a forward transform's spectrum into natural frequency order in place.
pub fn fft_natural_order<T: Copy>(buf: &mut [T], tuning: &Tuning) {
    reorder(buf, false, tuning);
}

/// Inverse of [`fft_natural_order`]: put natural frequency order back into stages' order.
pub fn fft_transform_order<T: Copy>(buf: &mut [T], tuning: &Tuning) {
    reorder(buf, true, tuning);
}

const TILE_LOG: u32 = 5; // 32x32 = 1024 Complex = 16 KB on stack
const INTERLEAVE_HELD: usize = 512;
const INTERLEAVE_CHUNKS: usize = 128;

fn reorder<T: Copy>(buf: &mut [T], back: bool, t: &Tuning) {
    let n = buf.len();
    if n < 2 {
        return;
    }
    let Some((part, twos)) = size_parts(n) else {
        panic!("{n} points are no transform's")
    };
    let block = 1usize << twos;
    let odd = n / block;
    let short = odd > 1 && n <= INTERLEAVE_HELD;
    let blocks = |buf: &mut [T]| {
        if !short {
            for blk in buf.chunks_exact_mut(block) {
                bit_reverse(blk, t);
            }
        }
    };
    if !back {
        blocks(buf);
    }
    if odd > 1 {
        interleave(buf, odd, &BLOCK_RESIDUES[part], (short, back));
    }
    if back {
        blocks(buf);
    }
}

fn bit_reverse<T: Copy>(x: &mut [T], t: &Tuning) {
    let bits = x.len().trailing_zeros();
    debug_assert!(x.len().is_power_of_two());
    if bits < 2 {
        return;
    }
    let side = (bits / 2).min(TILE_LOG);
    let (mid, len) = (bits - 2 * side, 1usize << side);
    let mut turned = [0usize; 1 << TILE_LOG];
    for (i, slot) in turned[..len].iter_mut().enumerate() {
        *slot = turned_bits(i, side);
    }
    let ptr = x.as_mut_ptr();
    if mid <= 1 {
        for b in 0..1usize << mid {
            for u in 0..len {
                for v in u + 1..len {
                    let at = |top: usize, low: usize| (top << (side + mid)) + (b << side) + low;
                    // SAFETY: both in bounds and distinct.
                    unsafe { core::ptr::swap(ptr.add(at(u, turned[v])), ptr.add(at(v, turned[u]))) };
                }
            }
        }
        return;
    }
    let ask_ahead = t.tile_ahead;
    let asks = t.tile_ask_from.is_some_and(|f| (size_of::<T>() << (2 * side + mid)) >= f);
    let line = t.line;
    let mut held = core::mem::MaybeUninit::<[T; 1 << (2 * TILE_LOG)]>::uninit();
    let held = held.as_mut_ptr() as *mut T;
    for b in 0..1usize << mid {
        let pair = turned_bits(b, mid);
        if b > pair {
            continue;
        }
        // SAFETY: runs stay within `x`, tile fits `held`.
        unsafe {
            let run = |a: usize, b: usize| ptr.add((a << (side + mid)) + (b << side));
            let ask = |a: usize, b: usize| {
                if !asks {
                    return;
                }
                let r = ptr.wrapping_add(((a + ask_ahead) << (side + mid)) + (b << side));
                for at in (0..len).step_by((line / size_of::<T>()).max(1)) {
                    ahead(r.wrapping_add(at));
                }
                ahead(r.wrapping_add(len - 1));
            };
            for a in 0..len {
                ask(a, b);
                core::ptr::copy_nonoverlapping(run(a, b), held.add(a << side), len);
            }
            for a in 0..len {
                ask(a, pair);
                let at = run(a, pair);
                for c in 0..len {
                    let from = held.add((turned[c] << side) + turned[a]);
                    if b == pair {
                        *at.add(c) = *from;
                    } else {
                        core::ptr::swap(at.add(c), from);
                    }
                }
            }
            if b != pair {
                for a in 0..len {
                    ask(a, b);
                    core::ptr::copy_nonoverlapping(held.add(a << side), run(a, b), len);
                }
            }
        }
    }
}

fn interleave<T: Copy>(x: &mut [T], rows: usize, to: &[u8; ODD_MAX], (turn, back): (bool, bool)) {
    let len = x.len() / rows;
    if x.len() <= INTERLEAVE_HELD {
        let bits = len.trailing_zeros();
        let mut held = core::mem::MaybeUninit::<[T; INTERLEAVE_HELD]>::uninit();
        // SAFETY: `x.len() <= INTERLEAVE_HELD`.
        let held = unsafe {
            core::ptr::copy_nonoverlapping(x.as_ptr(), held.as_mut_ptr() as *mut T, x.len());
            core::slice::from_raw_parts(held.as_ptr() as *const T, x.len())
        };
        #[allow(clippy::needless_range_loop)]
        for d in 0..rows {
            for q in 0..len {
                let col = if turn { turned_bits(q, bits) } else { q };
                let (in_rows, in_cols) = (d * len + q, col * rows + to[d] as usize);
                if back {
                    x[in_rows] = held[in_cols];
                } else {
                    x[in_cols] = held[in_rows];
                }
            }
        }
        return;
    }
    let reach = 1usize << (INTERLEAVE_HELD / rows).ilog2();
    let chunks = (len / reach).min(INTERLEAVE_CHUNKS);
    let chunk = len / chunks;
    if back {
        for blk in x.chunks_exact_mut(rows * chunk) {
            interleave(blk, rows, to, (false, true));
        }
    }
    let goes = |at: usize| if back { at % rows * chunks + at / rows } else { at % chunks * rows + at / chunks };
    let mut moved = [0u64; (ODD_MAX * INTERLEAVE_CHUNKS).div_ceil(64)];
    for start in 0..rows * chunks {
        if moved[start / 64] >> (start % 64) & 1 == 1 {
            continue;
        }
        let mut at = goes(start);
        while at != start {
            moved[at / 64] |= 1 << (at % 64);
            let (low, high) = x.split_at_mut(start.max(at) * chunk);
            low[start.min(at) * chunk..][..chunk].swap_with_slice(&mut high[..chunk]);
            at = goes(at);
        }
    }
    if !back {
        for blk in x.chunks_exact_mut(rows * chunk) {
            interleave(blk, rows, to, (false, false));
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct StageTables<'a> {
    outer: [(usize, usize, usize, &'a [Complex]); MAX_STAGES],
    core: usize,
    top_rad2: &'a [Complex],
    core_even: &'a [Complex],
}

impl<'a> StageTables<'a> {
    #[inline(always)]
    pub(crate) fn of(n: usize, tw: &'a impl FftTwiddles) -> Self {
        let (raw, core) = stages(n);
        let mut outer: [(usize, usize, usize, &[Complex]); MAX_STAGES] = [(0, 0, 0, &[]); MAX_STAGES];
        for (slot, (radix, len, leg)) in outer.iter_mut().zip(raw) {
            if radix != 0 {
                *slot = (radix, len, leg, tw.stage(radix, len));
            }
        }
        StageTables { outer, core, top_rad2: tw.top_rad2(), core_even: tw.core_even() }
    }

    // Test-only: outer stage `s`'s twiddle table.
    #[cfg(all(test, feature = "std"))]
    pub(crate) fn outer_table(&self, s: usize) -> *const Complex {
        self.outer[s].3.as_ptr()
    }

    // Complex point boundary past which the outermost forward odd stage reads only zeros.
    #[inline(always)]
    pub(crate) fn zp_cutoff(&self) -> usize {
        let (radix, _, leg, _) = self.outer[0];
        debug_assert!(radix != 0);
        (radix / 2 + 1) * leg
    }
}

#[inline(always)]
fn dif2<V: Lanes>(x: (V, V), y: (V, V), w: (V, V)) -> ((V, V), (V, V)) {
    (cadd(x, y), cmul(csub(x, y), w))
}

#[inline(always)]
fn dit2<V: Lanes>(x: (V, V), y: (V, V), w: (V, V)) -> ((V, V), (V, V)) {
    let b = cmul_conj(y, w);
    (cadd(x, b), csub(x, b))
}

// Out-of-place (or in-place) radix-2 pair pass over `len` points (`len >= V::N`, a multiple of `V::N`,
// and of 4 on AVX2). Bit-identical to `single_layer` on the same inputs and twiddles.
#[inline(always)]
unsafe fn pair_run<V: Lanes, D: FftDir, const ZP: bool>(
    src: [*const Complex; 2],
    dst: [*mut Complex; 2],
    tw: *const Complex,
    len: usize,
) {
    debug_assert!(len >= V::N && len.is_multiple_of(V::N) && (!ZP || !D::INV));
    if V::pair_fast::<ZP>(src, dst, tw, len, D::INV) {
        return;
    }
    let mut j = 0;
    while j < len {
        let a = V::load_complex(src[0].add(j));
        let w = V::load_complex(tw.add(j));
        if ZP {
            let v = cmul(a, w);
            V::store_complex(dst[0].add(j), a.0, a.1);
            V::store_complex(dst[1].add(j), v.0, v.1);
        } else {
            let b = V::load_complex(src[1].add(j));
            let (u, v) = if D::INV { dit2(a, b, w) } else { dif2(a, b, w) };
            V::store_complex(dst[0].add(j), u.0, u.1);
            V::store_complex(dst[1].add(j), v.0, v.1);
        }
        j += V::N;
    }
}

// Top radix-2 layer of half-size `h` for an odd-log2 core (`ZP`: `x[h..2h] == 0`), over `range`.
#[inline(always)]
unsafe fn single_layer<V: Lanes, D: FftDir, const ZP: bool>(
    x: *mut Complex,
    h: usize,
    tw: *const Complex,
    (from, to): (usize, usize),
) {
    debug_assert!(
        h >= V::N && h.is_multiple_of(V::N) && from <= to && to <= h && from.is_multiple_of(V::N) && to.is_multiple_of(V::N)
            && (!ZP || !D::INV)
    );
    if from == to {
        return;
    }
    if V::single_layer_fast::<ZP>(x, h, tw, (from, to), D::INV) {
        return;
    }
    let (a_ptr, b_ptr) = (x, x.add(h));
    let mut j = from;
    while j < to {
        let a = V::load_complex(a_ptr.add(j));
        let w = V::load_complex(tw.add(j));
        if ZP {
            let v = cmul(a, w);
            V::store_complex(b_ptr.add(j), v.0, v.1);
        } else {
            let b = V::load_complex(b_ptr.add(j));
            let (u, v) = if D::INV { dit2(a, b, w) } else { dif2(a, b, w) };
            V::store_complex(a_ptr.add(j), u.0, u.1);
            V::store_complex(b_ptr.add(j), v.0, v.1);
        }
        j += V::N;
    }
}

type Quad<V> = ((V, V), (V, V), (V, V), (V, V));

// Twiddle-free 4-point radix-4 core (DIF forward, DIT backward).
#[inline(always)]
pub(crate) fn bfly4_core<V: Lanes, D: FftDir>((x0, x1, x2, x3): Quad<V>) -> Quad<V> {
    if !D::INV {
        let t0 = cadd(x0, x2);
        let t2 = csub(x0, x2);
        let t1 = cadd(x1, x3);
        let d = csub(x1, x3);
        let t3 = (d.1, d.0.vneg());
        (cadd(t0, t1), csub(t0, t1), cadd(t2, t3), csub(t2, t3))
    } else {
        let t0 = cadd(x0, x1);
        let t1 = csub(x0, x1);
        let t2 = cadd(x2, x3);
        let t3 = cmul_pos_i(csub(x2, x3));
        (cadd(t0, t2), cadd(t1, t3), csub(t0, t2), csub(t1, t3))
    }
}

#[inline(always)]
#[allow(clippy::type_complexity)]
fn bfly4<V: Lanes, D: FftDir>(xs: Quad<V>, (w1, w2, w3): ((V, V), (V, V), (V, V))) -> Quad<V> {
    if !D::INV {
        let (y0, y1, y2, y3) = bfly4_core::<V, D>(xs);
        (y0, cmul(y1, w2), cmul(y2, w1), cmul(y3, w3))
    } else {
        let (x0, x1, x2, x3) = xs;
        bfly4_core::<V, D>((x0, cmul_conj(x1, w2), cmul_conj(x2, w1), cmul_conj(x3, w3)))
    }
}

// The twiddle rows `(w1, w2, w3)` of the radix-4 pass of quarter `q` in the `core_even` table.
#[inline(always)]
unsafe fn quad_tw(core_even: *const Complex, q: usize) -> [*const Complex; 3] {
    let w1 = core_even.add(q - 4);
    [w1, w1.add(q), w1.add(2 * q)]
}

// `len` radix-4 butterflies (`len >= V::N`, a multiple of `V::N`; of 4 with a `quad_fast` kernel):
// butterfly `j` reads `src[k][j]`, multiplies by `w[0..3][j]` and writes `dst[k][j]`; each `dst[k]`
// is either `src[k]` (in place) or disjoint from every `src`. `ZP`: `src[2]`, `src[3]` are zero and
// unread. `pass_4` runs one in place; `pass_16` runs them through its buffer, on the same values.
#[inline(always)]
unsafe fn quad_run<V: Lanes, D: FftDir, const ZP: bool>(
    src: [*const Complex; 4],
    dst: [*mut Complex; 4],
    w: [*const Complex; 3],
    len: usize,
) {
    debug_assert!(len >= V::N && len.is_multiple_of(V::N) && (!ZP || !D::INV));
    if V::quad_fast::<ZP>(src, dst, w, len, D::INV) {
        return;
    }
    quad_generic::<V, D, ZP>(src, dst, w, len);
}

// `quad_run`'s portable loop (`load_complex` lanes): the op graph `bound.rs` charges.
#[inline(always)]
unsafe fn quad_generic<V: Lanes, D: FftDir, const ZP: bool>(
    src: [*const Complex; 4],
    dst: [*mut Complex; 4],
    w: [*const Complex; 3],
    len: usize,
) {
    let mut j = 0;
    while j < len {
        let x0 = V::load_complex(src[0].add(j));
        let x1 = V::load_complex(src[1].add(j));
        let ws = (V::load_complex(w[0].add(j)), V::load_complex(w[1].add(j)), V::load_complex(w[2].add(j)));
        let (y0, y1, y2, y3) = if ZP {
            let t3 = (x1.1, x1.0.vneg());
            (cadd(x0, x1), cmul(csub(x0, x1), ws.1), cmul(cadd(x0, t3), ws.0), cmul(csub(x0, t3), ws.2))
        } else {
            let xs = (x0, x1, V::load_complex(src[2].add(j)), V::load_complex(src[3].add(j)));
            bfly4::<V, D>(xs, ws)
        };
        V::store_complex(dst[0].add(j), y0.0, y0.1);
        V::store_complex(dst[1].add(j), y1.0, y1.1);
        V::store_complex(dst[2].add(j), y2.0, y2.1);
        V::store_complex(dst[3].add(j), y3.0, y3.1);
        j += V::N;
    }
}

// 3-multiply radix-4 pass over four quarters of `q` points (`q >= V::N`).
#[inline(always)]
unsafe fn pass_4<V: Lanes, D: FftDir, const ZP: bool>(x: *mut Complex, q: usize, core_even: *const Complex) {
    debug_assert!(q >= V::N && q.is_multiple_of(V::N) && (!ZP || !D::INV));
    let p = [x, x.add(q), x.add(2 * q), x.add(3 * q)];
    quad_run::<V, D, ZP>(p.map(|p| p as *const Complex), p, quad_tw(core_even, q), q);
}

// `pass_4` restricted to columns `from..to` (endpoints multiples of `V::N`, and of 4 on AVX2),
// reading from `src` (may alias `dst`) and writing to `dst`.
#[inline(always)]
unsafe fn pass_4_range_io<V: Lanes, D: FftDir, const ZP: bool>(
    src: *const Complex,
    dst: *mut Complex,
    q: usize,
    core_even: *const Complex,
    (from, to): (usize, usize),
) {
    debug_assert!(
        q >= V::N && q.is_multiple_of(V::N) && from <= to && to <= q && from.is_multiple_of(V::N) && to.is_multiple_of(V::N)
            && (!ZP || !D::INV)
    );
    if from == to {
        return;
    }
    let s = if ZP {
        [src.add(from), src.add(q + from), src.add(from), src.add(from)]
    } else {
        [src.add(from), src.add(q + from), src.add(2 * q + from), src.add(3 * q + from)]
    };
    let d = [dst.add(from), dst.add(q + from), dst.add(2 * q + from), dst.add(3 * q + from)];
    let tw = quad_tw(core_even, q).map(|w| w.add(from));
    quad_run::<V, D, ZP>(s, d, tw, to - from);
}

// Columns per chunk of `pass_16`: its buffer holds `16 * SWEEP_COLS` points (16 KiB).
const SWEEP_COLS: usize = 64;

// `pass_16`'s chunk buffer, on a 64-byte boundary.
#[repr(C, align(64))]
struct SweepBuf([Complex; 16 * SWEEP_COLS]);

// Two radix-4 levels fused into one radix-16 sweep over `16 q` points (`q >= 16`, a power of two):
// forward, the pass of quarter `4 q` then the four passes of quarter `q` under it; backward, the
// reverse. It runs `SWEEP_COLS` columns at a time: the first level's butterflies read the chunk's
// 16 strided rows and write `buf`, the second's read `buf` and write the rows back, so a point
// crosses the cache hierarchy once per two levels. Every butterfly is a `quad_run` on the same
// values with the same twiddle entries as in `pass_4(4 q)` + `4 x pass_4(q)`; only the order of
// independent butterflies differs, so the output is bit-identical and `bound.rs` charges the sweep
// as the two passes (`test_pass_16_matches_pass_4_bit_for_bit`). `ZP` (forward only): the top half
// `x[8 q..16 q]` is zero and unread, as in `pass_4::<ZP>`. Run only where `Lanes::SWEEP_16`.
#[inline(always)]
unsafe fn pass_16<V: Lanes, D: FftDir, const ZP: bool>(
    x: *mut Complex,
    q: usize,
    core_even: *const Complex,
    buf: *mut Complex,
) {
    debug_assert!(q.is_power_of_two() && q >= 16 && q >= V::N && (!ZP || !D::INV));
    let big = 4 * q;
    let cols = if q < SWEEP_COLS { q } else { SWEEP_COLS };
    let (w_big, w_small) = (quad_tw(core_even, big), quad_tw(core_even, q));
    let mut j0 = 0;
    while j0 < q {
        // Chunk row `r`: `x[r q + j0..]` in memory, `buf[r cols..]` in the buffer. The level of
        // quarter `4 q` butterflies rows `a, a + 4, a + 8, a + 12` at twiddle `a q + j0`; the level
        // of quarter `q` in block `b`, rows `4 b..4 b + 4` at twiddle `j0`.
        let (rows, chunk) = (x.add(j0), w_big.map(|w| w.add(j0)));
        if !D::INV {
            for a in 0..4 {
                let w = chunk.map(|w| w.add(a * q));
                sweep_quad::<V, D, ZP>(rows, buf, [a, a + 4, a + 8, a + 12], q, cols, w, true);
            }
            for b in 0..4 {
                let w = w_small.map(|w| w.add(j0));
                sweep_quad::<V, D, false>(rows, buf, [4 * b, 4 * b + 1, 4 * b + 2, 4 * b + 3], q, cols, w, false);
            }
        } else {
            for b in 0..4 {
                let w = w_small.map(|w| w.add(j0));
                sweep_quad::<V, D, false>(rows, buf, [4 * b, 4 * b + 1, 4 * b + 2, 4 * b + 3], q, cols, w, true);
            }
            for a in 0..4 {
                let w = chunk.map(|w| w.add(a * q));
                sweep_quad::<V, D, false>(rows, buf, [a, a + 4, a + 8, a + 12], q, cols, w, false);
            }
        }
        j0 += cols;
    }
}

// One butterfly level of a `pass_16` chunk on rows `r` (row `r[k]` at `rows + r[k] q` in memory
// and at `buf + r[k] cols` in the buffer), twiddles `w`: memory to buffer (`to_buf`, reading only
// rows `r[0..2]` under `ZP`) or buffer to memory. A function and not a closure: a closure does not
// inherit the `#[target_feature]` of the `by_arch!` wrapper it is inlined into, so generic x86-64
// builds would compile the AVX2 kernel inside it as out-of-line intrinsic calls.
#[inline(always)]
unsafe fn sweep_quad<V: Lanes, D: FftDir, const ZP: bool>(
    rows: *mut Complex,
    buf: *mut Complex,
    r: [usize; 4],
    q: usize,
    cols: usize,
    w: [*const Complex; 3],
    to_buf: bool,
) {
    let mem = [rows.add(r[0] * q), rows.add(r[1] * q), rows.add(r[2] * q), rows.add(r[3] * q)];
    let tmp = [buf.add(r[0] * cols), buf.add(r[1] * cols), buf.add(r[2] * cols), buf.add(r[3] * cols)];
    if to_buf {
        quad_run::<V, D, ZP>(mem.map(|p| p as *const Complex), tmp, w, cols);
    } else {
        debug_assert!(!ZP);
        quad_run::<V, D, false>(tmp.map(|p| p as *const Complex), mem, w, cols);
    }
}

// L1-skewed tile dimensions for parallel peeled `pass_16_range` and `pass_8_range`: 32 columns per
// tile padded to stride 36 Complex (576 B = 9 cache lines) per row so rows 4 apart (2304 B) and
// adjacent rows (576 B) map to distinct sets in a 32 KiB 8-way L1d (4 KiB set span).
const PAR_SWEEP_COLS: usize = 32;
const PAR_SWEEP_STRIDE: usize = 36;

#[repr(C, align(64))]
struct ParSweep16Buf([Complex; 16 * PAR_SWEEP_STRIDE]);

#[repr(C, align(64))]
struct ParSweep8Buf([Complex; 8 * PAR_SWEEP_STRIDE]);

// Like `sweep_quad`, with independent tile row stride `buf_stride` (for L1 set skew) and optional
// separate memory read pointer `mem_src` (for out-of-place Stage 0). Free function (no closure)
// to stay safe inside `#[target_feature]` `by_arch!` wrappers.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn sweep_quad_strided<V: Lanes, D: FftDir, const ZP: bool>(
    mem_src: *const Complex,
    mem_dst: *mut Complex,
    buf: *mut Complex,
    r: [usize; 4],
    q: usize,
    cols: usize,
    buf_stride: usize,
    w: [*const Complex; 3],
    to_buf: bool,
) {
    let tmp = [
        buf.add(r[0] * buf_stride),
        buf.add(r[1] * buf_stride),
        buf.add(r[2] * buf_stride),
        buf.add(r[3] * buf_stride),
    ];
    if to_buf {
        let src = if ZP {
            [mem_src.add(r[0] * q), mem_src.add(r[1] * q), mem_src.add(r[0] * q), mem_src.add(r[0] * q)]
        } else {
            [mem_src.add(r[0] * q), mem_src.add(r[1] * q), mem_src.add(r[2] * q), mem_src.add(r[3] * q)]
        };
        quad_run::<V, D, ZP>(src, tmp, w, cols);
    } else {
        debug_assert!(!ZP);
        let dst = [mem_dst.add(r[0] * q), mem_dst.add(r[1] * q), mem_dst.add(r[2] * q), mem_dst.add(r[3] * q)];
        quad_run::<V, D, false>(tmp.map(|p| p as *const Complex), dst, w, cols);
    }
}

// Column-slab fused radix-16 sweep over `16 q` points (`from..to`, multiples of `V::N`, and of 4 on
// AVX2), reading from `src` (which may alias `dst`) and writing to `dst`. Bit-identical to
// `pass_4(4 q)` + `4 x pass_4(q)` (or reverse when `D::INV`).
#[inline(always)]
unsafe fn pass_16_range<V: Lanes, D: FftDir, const ZP: bool>(
    src: *const Complex,
    dst: *mut Complex,
    q: usize,
    core_even: *const Complex,
    (from, to): (usize, usize),
    buf: *mut Complex,
) {
    debug_assert!(
        q.is_power_of_two() && q >= 16 && q >= V::N && from <= to && to <= q
            && from.is_multiple_of(V::N) && to.is_multiple_of(V::N) && (!ZP || !D::INV)
    );
    if from == to {
        return;
    }
    let big = 4 * q;
    let (w_big, w_small) = (quad_tw(core_even, big), quad_tw(core_even, q));
    let mut j0 = from;
    while j0 < to {
        let cols = (to - j0).min(PAR_SWEEP_COLS);
        let (s_rows, d_rows) = (src.add(j0), dst.add(j0));
        let chunk = w_big.map(|w| w.add(j0));
        let ws = w_small.map(|w| w.add(j0));
        if !D::INV {
            for a in 0..4 {
                let w = chunk.map(|w| w.add(a * q));
                sweep_quad_strided::<V, D, ZP>(s_rows, d_rows, buf, [a, a + 4, a + 8, a + 12], q, cols, PAR_SWEEP_STRIDE, w, true);
            }
            for b in 0..4 {
                sweep_quad_strided::<V, D, false>(
                    s_rows, d_rows, buf, [4 * b, 4 * b + 1, 4 * b + 2, 4 * b + 3], q, cols, PAR_SWEEP_STRIDE, ws, false,
                );
            }
        } else {
            for b in 0..4 {
                sweep_quad_strided::<V, D, false>(
                    s_rows, d_rows, buf, [4 * b, 4 * b + 1, 4 * b + 2, 4 * b + 3], q, cols, PAR_SWEEP_STRIDE, ws, true,
                );
            }
            for a in 0..4 {
                let w = chunk.map(|w| w.add(a * q));
                sweep_quad_strided::<V, D, false>(s_rows, d_rows, buf, [a, a + 4, a + 8, a + 12], q, cols, PAR_SWEEP_STRIDE, w, false);
            }
        }
        j0 += cols;
    }
}

// Column-slab L1-tiled radix-8 sweep over `8 q` points (`from..to`), fusing `single_layer(4 q)` and
// `2 x pass_4(q)` (or reverse when `D::INV`) through a 4.5 KiB skewed tile so at most 4 memory rows
// are active simultaneously (avoiding 8-way L1d set thrashing at large strides). Bit-identical to
// `single_layer(4 q)` + `2 x pass_4(q)`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn pass_8_range<V: Lanes, D: FftDir, const ZP: bool>(
    src: *const Complex,
    dst: *mut Complex,
    q: usize,
    top_rad2: *const Complex,
    core_even: *const Complex,
    (from, to): (usize, usize),
    buf: *mut Complex,
) {
    debug_assert!(
        q.is_power_of_two() && q >= 16 && q >= V::N && from <= to && to <= q
            && from.is_multiple_of(V::N) && to.is_multiple_of(V::N) && (!ZP || !D::INV)
    );
    if from == to {
        return;
    }
    let w_small = quad_tw(core_even, q);
    let mut j0 = from;
    while j0 < to {
        let cols = (to - j0).min(PAR_SWEEP_COLS);
        let (s_rows, d_rows) = (src.add(j0), dst.add(j0));
        let ws = w_small.map(|w| w.add(j0));
        if !D::INV {
            for r in 0..4 {
                let ps = if ZP {
                    [s_rows.add(r * q), s_rows.add(r * q)]
                } else {
                    [s_rows.add(r * q), s_rows.add((r + 4) * q)]
                };
                let pd = [buf.add(r * PAR_SWEEP_STRIDE), buf.add((r + 4) * PAR_SWEEP_STRIDE)];
                pair_run::<V, D, ZP>(ps, pd, top_rad2.add(r * q + j0), cols);
            }
            for b in 0..2 {
                sweep_quad_strided::<V, D, false>(
                    s_rows, d_rows, buf, [4 * b, 4 * b + 1, 4 * b + 2, 4 * b + 3], q, cols, PAR_SWEEP_STRIDE, ws, false,
                );
            }
        } else {
            for b in 0..2 {
                sweep_quad_strided::<V, D, false>(
                    s_rows, d_rows, buf, [4 * b, 4 * b + 1, 4 * b + 2, 4 * b + 3], q, cols, PAR_SWEEP_STRIDE, ws, true,
                );
            }
            for r in 0..4 {
                let ps = [buf.add(r * PAR_SWEEP_STRIDE) as *const Complex, buf.add((r + 4) * PAR_SWEEP_STRIDE) as *const Complex];
                let pd = [d_rows.add(r * q), d_rows.add((r + 4) * q)];
                pair_run::<V, D, false>(ps, pd, top_rad2.add(r * q + j0), cols);
            }
        }
        j0 += cols;
    }
}

// Fused odd-log2 top radix-2 + radix-4 pass over `8 q` points (`q >= V::N`), columns `from..to`.
#[inline(always)]
unsafe fn top_pass_8<V: Lanes, D: FftDir, const ZP: bool>(
    x: *mut Complex,
    q: usize,
    top_rad2: *const Complex,
    core_even: *const Complex,
    (from, to): (usize, usize),
) {
    debug_assert!(
        q >= V::N && q.is_multiple_of(V::N) && from <= to && to <= q && from.is_multiple_of(V::N) && to.is_multiple_of(V::N)
    );
    debug_assert!(!ZP || !D::INV);
    if from == to {
        return;
    }
    if V::top_pass_8_fast::<ZP>(x, q, top_rad2, core_even, (from, to), D::INV) {
        return;
    }
    let w1_ptr = core_even.add(q - 4);
    let (w2_ptr, w3_ptr) = (w1_ptr.add(q), w1_ptr.add(2 * q));
    let mut j = from;
    while j < to {
        let p = |k: usize| x.add(k * q + j);
        let mut lo = (V::load_complex(p(0)), V::load_complex(p(1)), V::load_complex(p(2)), V::load_complex(p(3)));
        let (r0, r1, r2, r3) = (
            V::load_complex(top_rad2.add(j)),
            V::load_complex(top_rad2.add(q + j)),
            V::load_complex(top_rad2.add(2 * q + j)),
            V::load_complex(top_rad2.add(3 * q + j)),
        );
        let ws = (V::load_complex(w1_ptr.add(j)), V::load_complex(w2_ptr.add(j)), V::load_complex(w3_ptr.add(j)));
        let hi = if ZP {
            let hi = (cmul(lo.0, r0), cmul(lo.1, r1), cmul(lo.2, r2), cmul(lo.3, r3));
            lo = bfly4::<V, D>(lo, ws);
            bfly4::<V, D>(hi, ws)
        } else {
            let mut hi = (V::load_complex(p(4)), V::load_complex(p(5)), V::load_complex(p(6)), V::load_complex(p(7)));
            if !D::INV {
                (lo.0, hi.0) = dif2(lo.0, hi.0, r0);
                (lo.1, hi.1) = dif2(lo.1, hi.1, r1);
                (lo.2, hi.2) = dif2(lo.2, hi.2, r2);
                (lo.3, hi.3) = dif2(lo.3, hi.3, r3);
                lo = bfly4::<V, D>(lo, ws);
                hi = bfly4::<V, D>(hi, ws);
            } else {
                lo = bfly4::<V, D>(lo, ws);
                hi = bfly4::<V, D>(hi, ws);
                (lo.0, hi.0) = dit2(lo.0, hi.0, r0);
                (lo.1, hi.1) = dit2(lo.1, hi.1, r1);
                (lo.2, hi.2) = dit2(lo.2, hi.2, r2);
                (lo.3, hi.3) = dit2(lo.3, hi.3, r3);
            }
            hi
        };
        let ys = [lo.0, lo.1, lo.2, lo.3, hi.0, hi.1, hi.2, hi.3];
        for (k, y) in ys.into_iter().enumerate() {
            V::store_complex(p(k), y.0, y.1);
        }
        j += V::N;
    }
}

#[inline(always)]
unsafe fn double_layer<V: Lanes, D: FftDir>(x: *mut Complex, m: usize, q: usize, core_even: *const Complex) {
    let mut k = 0;
    while k < m {
        pass_4::<V, D, false>(x.add(k), q, core_even);
        k += 4 * q;
    }
}

// Build half-size `H`'s twiddle vector in `split::<H>`'s native lane order.
#[inline(always)]
unsafe fn narrow_tw<V: Lanes, const H: usize>() -> (V, V) {
    let roots: &[Complex] = match H {
        2 => &ROOT4,
        4 => &ROOT8,
        8 => &ROOT16,
        _ => unreachable!(),
    };
    if H == V::N {
        return V::load_complex(roots.as_ptr());
    }
    let mut at = [Complex::ZERO; 2 * MAX_LANES];
    for (i, slot) in at[..2 * V::N].iter_mut().enumerate() {
        *slot = Complex::new(i as f64, 0.0);
    }
    let (a, _) = V::load_complex(at.as_ptr());
    let (b, _) = V::load_complex(at.as_ptr().add(V::N));
    let (first, _) = V::split::<H>(a, b);
    let mut mapped = [Complex::ZERO; MAX_LANES];
    V::store_complex(mapped.as_mut_ptr(), first, V::splat(0.0));
    for slot in &mut mapped[..V::N] {
        let j = (slot.re as usize) % (2 * H);
        debug_assert!(j < H);
        *slot = roots[j];
    }
    V::load_complex(mapped.as_ptr())
}

#[inline(always)]
fn narrow_step<V: Lanes, D: FftDir, const H: usize>(
    a: (V, V),
    b: (V, V),
    w: (V, V),
) -> ((V, V), (V, V)) {
    let (x, y) = if H == V::N {
        (a, b)
    } else {
        let (xr, yr) = V::split::<H>(a.0, b.0);
        let (xi, yi) = V::split::<H>(a.1, b.1);
        ((xr, xi), (yr, yi))
    };
    let (u, v) = match (H, D::INV) {
        (1, _) => (cadd(x, y), csub(x, y)),
        (_, false) => dif2(x, y, w),
        (_, true) => dit2(x, y, w),
    };
    if H == V::N {
        (u, v)
    } else {
        let (ar, br) = V::join::<H>(u.0, v.0);
        let (ai, bi) = V::join::<H>(u.1, v.1);
        ((ar, ai), (br, bi))
    }
}

// Run narrow layers from half-size `TOP` down to `1` (`2 * V::N` points per iter).
#[inline(always)]
unsafe fn narrow_run<V: Lanes, D: FftDir, const TOP: usize>(x: *mut Complex, n: usize) {
    debug_assert!(TOP <= V::N && n.is_multiple_of(2 * V::N));
    if TOP == 2 && V::narrow_radix4(x, n, D::INV) {
        return;
    }
    if TOP == 8 && V::leaf_16_fast(x, n, D::INV) {
        return;
    }
    let none = (V::splat(0.0), V::splat(0.0));
    let t2 = if TOP >= 2 && V::N >= 2 { narrow_tw::<V, 2>() } else { none };
    let t4 = if TOP >= 4 && V::N >= 4 { narrow_tw::<V, 4>() } else { none };
    let t8 = if TOP >= 8 && V::N >= 8 { narrow_tw::<V, 8>() } else { none };
    let mut k = 0;
    while k < n {
        let mut a = V::load_complex(x.add(k));
        let mut b = V::load_complex(x.add(k + V::N));
        if !D::INV {
            if TOP >= 8 && V::N >= 8 {
                (a, b) = narrow_step::<V, D, 8>(a, b, t8);
            }
            if TOP >= 4 && V::N >= 4 {
                (a, b) = narrow_step::<V, D, 4>(a, b, t4);
            }
            if TOP >= 2 && V::N >= 2 {
                (a, b) = narrow_step::<V, D, 2>(a, b, t2);
            }
            (a, b) = narrow_step::<V, D, 1>(a, b, none);
        } else {
            (a, b) = narrow_step::<V, D, 1>(a, b, none);
            if TOP >= 2 && V::N >= 2 {
                (a, b) = narrow_step::<V, D, 2>(a, b, t2);
            }
            if TOP >= 4 && V::N >= 4 {
                (a, b) = narrow_step::<V, D, 4>(a, b, t4);
            }
            if TOP >= 8 && V::N >= 8 {
                (a, b) = narrow_step::<V, D, 8>(a, b, t8);
            }
        }
        V::store_complex(x.add(k), a.0, a.1);
        V::store_complex(x.add(k + V::N), b.0, b.1);
        k += 2 * V::N;
    }
}

#[inline(always)]
unsafe fn narrow_tail<V: Lanes, D: FftDir>(x: *mut Complex, n: usize, top: usize) {
    debug_assert!(V::N > 1 && top <= V::N);
    match top {
        1 => narrow_run::<V, D, 1>(x, n),
        2 => narrow_run::<V, D, 2>(x, n),
        4 => narrow_run::<V, D, 4>(x, n),
        8 => narrow_run::<V, D, 8>(x, n),
        _ => unreachable!(),
    }
}

#[inline(always)]
unsafe fn unit_pass_4_scalar<D: FftDir>(x: *mut Complex, m: usize) {
    let mut k = 0;
    while k < m {
        let (y0, y1, y2, y3) = bfly4_core::<f64, D>((
            f64::load_complex(x.add(k)),
            f64::load_complex(x.add(k + 1)),
            f64::load_complex(x.add(k + 2)),
            f64::load_complex(x.add(k + 3)),
        ));
        f64::store_complex(x.add(k), y0.0, y0.1);
        f64::store_complex(x.add(k + 1), y1.0, y1.1);
        f64::store_complex(x.add(k + 2), y2.0, y2.1);
        f64::store_complex(x.add(k + 3), y3.0, y3.1);
        k += 4;
    }
}

#[inline(always)]
fn leaf_log(t: &Tuning) -> u32 {
    (t.leaf_log & !1).max(4)
}

// Least power of 4 >= `V::N` (4 for NEON/Wasm/AVX2, 16 for AVX-512); below it runs `narrow_run`.
const fn min_q(lanes: usize) -> usize {
    if lanes <= 4 { 4 } else { 16 }
}

// Even-log2 leaf (`m = 4^p`); `TOP_DONE`: top radix-4 pass was run by `top_pass_8`.
#[inline(always)]
unsafe fn leaf_even<V: Lanes, D: FftDir, const TOP_DONE: bool>(x: *mut Complex, m: usize, core_even: *const Complex) {
    debug_assert!(m.is_power_of_two() && m.trailing_zeros().is_multiple_of(2));
    if m < 4 {
        return;
    }
    if V::N == 1 {
        if !D::INV {
            let mut q = if TOP_DONE { m / 16 } else { m / 4 };
            while q >= 4 {
                double_layer::<f64, D>(x, m, q, core_even);
                q /= 4;
            }
            unit_pass_4_scalar::<D>(x, m);
        } else {
            debug_assert!(!TOP_DONE);
            unit_pass_4_scalar::<D>(x, m);
            let mut q = 4;
            while q <= m / 4 {
                double_layer::<f64, D>(x, m, q, core_even);
                q *= 4;
            }
        }
        return;
    }
    if m < 2 * V::N {
        return leaf_even::<f64, D, TOP_DONE>(x, m, core_even);
    }
    let min_q = min_q(V::N);
    let narrow_top = min_q / 2;
    debug_assert!(!TOP_DONE || m / 4 >= min_q);
    let top = if TOP_DONE { m / 16 } else { m / 4 };
    // The `min_q` pass stays peeled out of the loops: the plain `while q >= min_q` form measured
    // about 2% slower on power-of-two products (NEON).
    if !D::INV {
        let mut q = top;
        while q > min_q {
            double_layer::<V, D>(x, m, q, core_even);
            q /= 4;
        }
        if q == min_q {
            if !(min_q == 4 && V::leaf_16_fast(x, m, D::INV)) {
                double_layer::<V, D>(x, m, min_q, core_even);
                narrow_tail::<V, D>(x, m, narrow_top);
            }
        } else {
            narrow_tail::<V, D>(x, m, narrow_top);
        }
    } else if top >= min_q {
        if !(min_q == 4 && V::leaf_16_fast(x, m, D::INV)) {
            narrow_tail::<V, D>(x, m, narrow_top);
            double_layer::<V, D>(x, m, min_q, core_even);
        }
        let mut q = min_q * 4;
        while q <= top {
            double_layer::<V, D>(x, m, q, core_even);
            q *= 4;
        }
    } else {
        narrow_tail::<V, D>(x, m, narrow_top);
    }
}

// Even-power-of-two block `n = 4^p`, depth-first past `leaf_log`; `TOP_DONE`: its top radix-4
// pass was run by `top_pass_8`.
#[inline(always)]
unsafe fn core_even_block<V: Lanes, D: FftDir, const TOP_DONE: bool>(
    x: *mut Complex,
    n: usize,
    core_even: *const Complex,
    t: &Tuning,
    zp: bool,
) {
    debug_assert!(n.is_power_of_two() && n.trailing_zeros().is_multiple_of(2));
    debug_assert!(!TOP_DONE || !zp);
    let log = n.trailing_zeros();
    let leaf_log = leaf_log(t);
    if log <= leaf_log {
        if TOP_DONE {
            return leaf_even::<V, D, true>(x, n, core_even);
        }
        if !D::INV && zp {
            debug_assert!(n >= 64);
            pass_4::<V, D, true>(x, n / 4, core_even);
            return leaf_even::<V, D, true>(x, n, core_even);
        }
        return leaf_even::<V, D, false>(x, n, core_even);
    }
    let leaf_len = 1usize << leaf_log;
    let levels = (log - leaf_log) / 2;
    let start = TOP_DONE as u32;
    // Levels `start..levels` above the leaves; with `sweep_16`, pairs `(l, l + 1)` from `start` run
    // as one `pass_16` (level `l` its head) and an odd count leaves the bottom level (the smallest
    // blocks) to a `pass_4`.
    let fused = sweep_16::<V>() && levels - start >= 2;
    let paired = if fused { (levels - start) & !1 } else { 0 };
    let mut buf = core::mem::MaybeUninit::<SweepBuf>::uninit();
    let buf = buf.as_mut_ptr() as *mut Complex;
    let mut at = 0;
    while at < n {
        if !D::INV {
            let mut level = start;
            while level < levels {
                let len = n >> (2 * level);
                let head = level - start < paired;
                if at & (len - 1) == 0 {
                    let first = zp && at == 0 && level == 0;
                    match (head, first) {
                        (true, true) => pass_16::<V, D, true>(x, len / 16, core_even, buf),
                        (true, false) => pass_16::<V, D, false>(x.add(at), len / 16, core_even, buf),
                        (false, true) => pass_4::<V, D, true>(x, len / 4, core_even),
                        (false, false) => pass_4::<V, D, false>(x.add(at), len / 4, core_even),
                    }
                }
                level += if head { 2 } else { 1 };
            }
        }
        leaf_even::<V, D, false>(x.add(at), leaf_len, core_even);
        at += leaf_len;
        if D::INV {
            let mut level = levels;
            while level > start {
                level -= 1;
                // `level` ends a pair: its head `level - 1` runs both.
                let tail = level - start < paired;
                if tail {
                    level -= 1;
                }
                let len = n >> (2 * level);
                if at & (len - 1) == 0 {
                    if tail {
                        pass_16::<V, D, false>(x.add(at - len), len / 16, core_even, buf);
                    } else {
                        pass_4::<V, D, false>(x.add(at - len), len / 4, core_even);
                    }
                }
            }
        }
    }
}

// Whether `core_even_block` fuses radix-4 level pairs into `pass_16` sweeps on this backend
// (`Lanes::SWEEP_16`; tests may force either path on every backend with `force_sweep_16`).
#[inline(always)]
fn sweep_16<V: Lanes>() -> bool {
    #[cfg(all(test, feature = "std"))]
    if let Some(force) = SWEEP_16_FORCE.with(|f| f.get()) {
        return force;
    }
    V::SWEEP_16
}

#[cfg(all(test, feature = "std"))]
std::thread_local! {
    static SWEEP_16_FORCE: core::cell::Cell<Option<bool>> = const { core::cell::Cell::new(None) };
}

// Test-only: force `pass_16` sweeps on (`Some(true)`) or off on this thread; `None` restores the
// backend's `Lanes::SWEEP_16`.
#[cfg(all(test, feature = "std"))]
pub(crate) fn force_sweep_16(force: Option<bool>) {
    SWEEP_16_FORCE.with(|f| f.set(force));
}

// Test-only: `len` butterflies of `rows` (four rows of `len` points) by `tw` (three rows), through
// `quad_run` (`fast`: the backend's `quad_fast` where it has one) or `quad_generic`, in place or
// into a fresh buffer. Returns the four output rows.
#[cfg(all(test, feature = "std"))]
#[inline(always)]
unsafe fn quad_kernel_on<V: Lanes, D: FftDir>(
    rows: &[Complex],
    tw: &[Complex],
    len: usize,
    zp: bool,
    in_place: bool,
    fast: bool,
) -> std::vec::Vec<Complex> {
    assert!(len >= V::N && len.is_multiple_of(V::N) && rows.len() == 4 * len && tw.len() == 3 * len);
    let mut data = rows.to_vec();
    let mut out = std::vec![Complex::new(f64::NAN, f64::NAN); 4 * len];
    let (sp, dp) = if in_place {
        let p = data.as_mut_ptr();
        (p as *const Complex, p)
    } else {
        (data.as_ptr(), out.as_mut_ptr())
    };
    let src = [sp, sp.add(len), sp.add(2 * len), sp.add(3 * len)];
    let dst = [dp, dp.add(len), dp.add(2 * len), dp.add(3 * len)];
    let w = [tw.as_ptr(), tw.as_ptr().add(len), tw.as_ptr().add(2 * len)];
    match (fast, zp) {
        (true, true) => quad_run::<V, D, true>(src, dst, w, len),
        (true, false) => quad_run::<V, D, false>(src, dst, w, len),
        (false, true) => quad_generic::<V, D, true>(src, dst, w, len),
        (false, false) => quad_generic::<V, D, false>(src, dst, w, len),
    }
    if in_place {
        data
    } else {
        out
    }
}

by_arch!(
    #[cfg(all(test, feature = "std"))]
    pub(crate) fn quad_kernel<D: FftDir>(
        rows: &[Complex],
        tw: &[Complex],
        len: usize,
        zp: bool,
        in_place: bool,
        fast: bool,
    ) -> std::vec::Vec<Complex> => quad_kernel_on
);

#[inline(always)]
unsafe fn core_block<V: Lanes, D: FftDir>(
    x: *mut Complex,
    n: usize,
    top_rad2: *const Complex,
    core_even: *const Complex,
    t: &Tuning,
    zp: bool,
) {
    debug_assert!(n.is_power_of_two());
    if n < 2 {
        return;
    }
    if n == 2 {
        let (a, b) = (*x, *x.add(1));
        *x = a + b;
        *x.add(1) = a - b;
        return;
    }
    if n.trailing_zeros().is_multiple_of(2) {
        return core_even_block::<V, D, false>(x, n, core_even, t, zp);
    }
    if V::N > 1 && n < 2 * V::N {
        return core_block::<f64, D>(x, n, top_rad2, core_even, t, zp);
    }
    let half = n / 2;
    // Only while the halves are at most `TOP_RADIX8_REACH` levels past a leaf (the halves then run
    // depth-first under the fused pass): further out, its eight data and seven twiddle streams sit a
    // power-of-two stride of at least `16 << leaf_log` bytes apart and share cache sets.
    let near_leaf = half.trailing_zeros() <= leaf_log(t) + V::TOP_RADIX8_REACH;
    if V::TOP_RADIX8 && n / 8 >= min_q(V::N).max(V::TOP_RADIX8_MIN_Q) && near_leaf {
        if !D::INV {
            if zp {
                top_pass_8::<V, D, true>(x, n / 8, top_rad2, core_even, (0, n / 8));
            } else {
                top_pass_8::<V, D, false>(x, n / 8, top_rad2, core_even, (0, n / 8));
            }
        }
        if V::TOP_RADIX8_REACH == 0 {
            // The halves are leaves: keep the depth-first loop out of this instantiation.
            leaf_even::<V, D, true>(x, half, core_even);
            leaf_even::<V, D, true>(x.add(half), half, core_even);
        } else {
            // One call site, so the depth-first loop is inlined once rather than per half.
            for h in [x, x.add(half)] {
                core_even_block::<V, D, true>(h, half, core_even, t, false);
            }
        }
        if D::INV {
            top_pass_8::<V, D, false>(x, n / 8, top_rad2, core_even, (0, n / 8));
        }
        return;
    }
    if !D::INV {
        if zp {
            single_layer::<V, D, true>(x, half, top_rad2, (0, half));
        } else {
            single_layer::<V, D, false>(x, half, top_rad2, (0, half));
        }
    }
    if half >= 2 * V::N || V::N == 1 {
        core_even_block::<V, D, false>(x, half, core_even, t, false);
        core_even_block::<V, D, false>(x.add(half), half, core_even, t, false);
    } else {
        narrow_tail::<V, D>(x, n, half / 2);
    }
    if D::INV {
        single_layer::<V, D, false>(x, half, top_rad2, (0, half));
    }
}

#[inline(always)]
unsafe fn core_2_on<V: Lanes, D: FftDir>(
    buf: &mut [Complex],
    top_rad2: &[Complex],
    core_even: &[Complex],
    t: &Tuning,
    zp: bool,
) {
    core_block::<V, D>(buf.as_mut_ptr(), buf.len(), top_rad2.as_ptr(), core_even.as_ptr(), t, !D::INV && zp);
}

by_arch!(pub(crate) fn core_2<D: FftDir>(buf: &mut [Complex], top_rad2: &[Complex], core_even: &[Complex], t: &Tuning, zp: bool) => core_2_on);

// Test-only: an odd-log2 `core_2` (`n >= 32`) with its top layer unfused (`single_layer`, then each
// half as `core_block` runs it without `top_pass_8`), the reference `top_pass_8` must match bit for bit.
#[cfg(all(test, feature = "std"))]
#[inline(always)]
unsafe fn core_2_unfused_on<V: Lanes, D: FftDir>(
    buf: &mut [Complex],
    top_rad2: &[Complex],
    core_even: &[Complex],
    t: &Tuning,
    zp: bool,
) {
    let (x, half) = (buf.as_mut_ptr(), buf.len() / 2);
    assert!(buf.len() >= 32 && half.is_power_of_two() && half.trailing_zeros().is_multiple_of(2));
    let (tw, ce) = (top_rad2.as_ptr(), core_even.as_ptr());
    if !D::INV {
        if zp {
            single_layer::<V, D, true>(x, half, tw, (0, half));
        } else {
            single_layer::<V, D, false>(x, half, tw, (0, half));
        }
    }
    core_even_block::<V, D, false>(x, half, ce, t, false);
    core_even_block::<V, D, false>(x.add(half), half, ce, t, false);
    if D::INV {
        single_layer::<V, D, false>(x, half, tw, (0, half));
    }
}

#[cfg(all(test, feature = "std"))]
by_arch!(pub(crate) fn core_2_unfused<D: FftDir>(buf: &mut [Complex], top_rad2: &[Complex], core_even: &[Complex], t: &Tuning, zp: bool) => core_2_unfused_on);

// Radix-3 butterfly core (`t1 = x1 + x2`, `t2 = x1 - x2`).
#[inline(always)]
pub(crate) fn bfly3_core<V: Lanes, D: FftDir>(x0: (V, V), (t1, t2): ((V, V), (V, V))) -> ((V, V), (V, V), (V, V)) {
    let half = V::splat(0.5);
    let s1 = V::splat(if D::INV { R3_S1 } else { -R3_S1 });
    let y0 = cadd(x0, t1);
    let m1 = (half.fnmadd(t1.0, x0.0), half.fnmadd(t1.1, x0.1));
    let m2 = (s1.vmul(t2.1).vneg(), s1.vmul(t2.0));
    (y0, cadd(m1, m2), csub(m1, m2))
}

// One twiddled radix-`R` outer-stage butterfly (`R` = 3 or 5) on `x` in registers: forward (DIF)
// `bfly*_core` then twiddles, backward (DIT) conjugate twiddles then the core. Twiddle `k`
// (`1 <= k < R`) is at `tw + (k - 1) * stride`. `ZP` (forward only): `x[R / 2 + 1..]` are zero and
// unread. `pass_3`, `pass_5` and the fused `pass_9` run it, so a value takes the same ops in each.
#[inline(always)]
unsafe fn odd_bfly<V: Lanes, D: FftDir, const R: usize, const ZP: bool>(
    x: &mut [(V, V); R],
    tw: *const Complex,
    stride: usize,
) {
    match R {
        3 => {
            let (w1, w2) = (odd_tw::<V>(tw, stride, 1), odd_tw::<V>(tw, stride, 2));
            let ts = if ZP {
                (x[1], x[1])
            } else {
                let (mut x1, mut x2) = (x[1], x[2]);
                if D::INV {
                    x1 = cmul_conj(x1, w1);
                    x2 = cmul_conj(x2, w2);
                }
                (cadd(x1, x2), csub(x1, x2))
            };
            let (y0, mut y1, mut y2) = bfly3_core::<V, D>(x[0], ts);
            if !D::INV {
                y1 = cmul(y1, w1);
                y2 = cmul(y2, w2);
            }
            (x[0], x[1], x[2]) = (y0, y1, y2);
        }
        5 => {
            let (w1, w2, w3, w4) = (
                odd_tw::<V>(tw, stride, 1),
                odd_tw::<V>(tw, stride, 2),
                odd_tw::<V>(tw, stride, 3),
                odd_tw::<V>(tw, stride, 4),
            );
            let ts = if ZP {
                (x[1], x[2], x[1], x[2])
            } else {
                let (mut x1, mut x2, mut x3, mut x4) = (x[1], x[2], x[3], x[4]);
                if D::INV {
                    x1 = cmul_conj(x1, w1);
                    x2 = cmul_conj(x2, w2);
                    x3 = cmul_conj(x3, w3);
                    x4 = cmul_conj(x4, w4);
                }
                (cadd(x1, x4), cadd(x2, x3), csub(x1, x4), csub(x2, x3))
            };
            let (y0, mut y1, mut y2, mut y3, mut y4) = bfly5_core::<V, D>(x[0], ts);
            if !D::INV {
                y1 = cmul(y1, w1);
                y2 = cmul(y2, w2);
                y3 = cmul(y3, w3);
                y4 = cmul(y4, w4);
            }
            (x[0], x[1], x[2], x[3], x[4]) = (y0, y1, y2, y3, y4);
        }
        _ => unreachable!(),
    }
}

// Twiddle `w^k` of an `odd_bfly` (`k >= 1`, `stride` apart from `w^1` at `tw`). A function and not
// a closure: a closure does not inherit the `#[target_feature]` of a `by_arch!` wrapper.
#[inline(always)]
unsafe fn odd_tw<V: Lanes>(tw: *const Complex, stride: usize, k: usize) -> (V, V) {
    V::load_complex(tw.add((k - 1) * stride))
}

// Load the `R` legs (`leg` apart) of a radix-`R` butterfly at `p`; `ZP` leaves the zero upper legs unread.
#[inline(always)]
unsafe fn load_legs<V: Lanes, const R: usize, const ZP: bool>(p: *const Complex, leg: usize) -> [(V, V); R] {
    let mut x = [(V::splat(0.0), V::splat(0.0)); R];
    for (k, xk) in x.iter_mut().enumerate() {
        if !ZP || k <= R / 2 {
            *xk = V::load_complex(p.add(k * leg));
        }
    }
    x
}

#[inline(always)]
unsafe fn store_legs<V: Lanes, const R: usize>(p: *mut Complex, leg: usize, x: &[(V, V); R]) {
    for (k, xk) in x.iter().enumerate() {
        V::store_complex(p.add(k * leg), xk.0, xk.1);
    }
}

#[inline(always)]
unsafe fn pass_3<V: Lanes, D: FftDir, const ZP: bool>(
    buf: *mut Complex,
    total: usize,
    len: usize,
    leg: usize,
    tw: *const Complex,
    (from, to): (usize, usize),
) {
    debug_assert!((to - from).is_multiple_of(V::N) && (!ZP || (!D::INV && total == len)));
    if from == to {
        return;
    }
    if from.is_multiple_of(V::N) && V::pass_odd_fast::<3, ZP>(buf.add(from), total, len, leg, tw.add(from), to - from, D::INV, None) {
        return;
    }
    let mut block = 0;
    while block < total {
        let base = buf.add(block);
        let mut j = from;
        while j < to {
            let mut x = load_legs::<V, 3, ZP>(base.add(j), leg);
            odd_bfly::<V, D, 3, ZP>(&mut x, tw.add(j), leg);
            store_legs(base.add(j), leg, &x);
            j += V::N;
        }
        if ZP {
            break;
        }
        block += len;
    }
}

// Prefetch `at` in each of a radix-`r` pass's `r` legs and `r - 1` twiddle legs.
#[inline(always)]
fn ask_legs(buf: *mut Complex, tw: *const Complex, r: usize, leg: usize, at: usize) {
    for i in 0..r {
        ahead(buf.wrapping_add(i * leg + at));
        if i + 1 < r {
            ahead(tw.wrapping_add(i * leg + at));
        }
    }
}

type Quint<V> = ((V, V), (V, V), (V, V), (V, V), (V, V));

// Winograd radix-5 butterfly core (`t1..4 = x1+-x4, x2+-x3`).
#[inline(always)]
#[allow(clippy::type_complexity)]
pub(crate) fn bfly5_core<V: Lanes, D: FftDir>(
    x0: (V, V),
    (t1, t2, t3, t4): ((V, V), (V, V), (V, V), (V, V)),
) -> Quint<V> {
    let quarter = V::splat(0.25);
    let c2 = V::splat(R5_C2);
    let s1 = V::splat(if D::INV { R5_S1 } else { -R5_S1 });
    let s2 = V::splat(if D::INV { R5_S2 } else { -R5_S2 });
    let t5 = cadd(t1, t2);
    let y0 = cadd(x0, t5);
    let m1 = (quarter.fnmadd(t5.0, x0.0), quarter.fnmadd(t5.1, x0.1));
    let td = csub(t1, t2);
    let m2 = (c2.vmul(td.0), c2.vmul(td.1));
    let a1 = cadd(m1, m2);
    let a2 = csub(m1, m2);
    let b1 = (s2.fmadd(t4.0, s1.vmul(t3.0)), s2.fmadd(t4.1, s1.vmul(t3.1)));
    let b2 = (s1.fnmadd(t4.0, s2.vmul(t3.0)), s1.fnmadd(t4.1, s2.vmul(t3.1)));
    let (ib1, ib2) = (cmul_pos_i(b1), cmul_pos_i(b2));
    (y0, cadd(a1, ib1), cadd(a2, ib2), csub(a2, ib2), csub(a1, ib1))
}

#[inline(always)]
unsafe fn pass_5<V: Lanes, D: FftDir, const ZP: bool>(
    buf: *mut Complex,
    total: usize,
    len: usize,
    leg: usize,
    tw: *const Complex,
    (from, to): (usize, usize),
    t: &Tuning,
) {
    debug_assert!((to - from).is_multiple_of(V::N) && (!ZP || (!D::INV && total == len)));
    if from == to {
        return;
    }
    let far = V::N > 1 && t.prefetch_from.is_some_and(|f| leg >= f);
    if from.is_multiple_of(V::N)
        && V::pass_odd_fast::<5, ZP>(
            buf.add(from),
            total,
            len,
            leg,
            tw.add(from),
            to - from,
            D::INV,
            far.then_some(t.prefetch_ahead),
        )
    {
        return;
    }
    let mut block = 0;
    while block < total {
        let base = buf.add(block);
        let mut j = from;
        while j < to {
            if far {
                ask_legs(base, tw, 5, leg, j + t.prefetch_ahead);
            }
            let mut x = load_legs::<V, 5, ZP>(base.add(j), leg);
            odd_bfly::<V, D, 5, ZP>(&mut x, tw.add(j), leg);
            store_legs(base.add(j), leg, &x);
            j += V::N;
        }
        if ZP {
            break;
        }
        block += len;
    }
}

// Two radix-3 outer stages in one sweep, a radix-9 pass (odd parts 9, 27 and 45; PERF2-M1): the
// outer stage (`len`, `leg`, table `tw`), then the inner one over each of the outer stage's 3 legs
// (length `leg`, leg `h = leg / 3`, table `tw_in`), with the 9 points `x[b * leg + a * h + j]` in
// registers per `j`. Every value takes the ops and twiddles (read from the same stage tables) that
// `pass_3` gives it one stage after the other (`odd_bfly` on each column `a`, then each row `b`;
// backward the rows first), so the result is bit-identical to the two passes (finite values; on
// AVX2 a NaN's payload may differ), with one sweep of the data instead of two (`h` must be a whole
// number of vectors: `fused_pairs`). A backend fuses
// (`Lanes::PASS9_MAX_H`) only if its fused pass runs its `pass_3`'s op graph: this generic one where
// `pass_3` is generic; NEON runs both as one-complex-per-register kernels (`Lanes::pass_9_fast`,
// `pass_odd_fast::<3>`) of the same graph; AVX2+FMA and AVX-512 `pass_9_fast` run their
// `pass_odd_fast::<3>`'s butterfly (`avx2_bfly3_aos`/`avx512_bfly3_aos`), which rounds unlike this
// one.
//
// Radix 25 (5 * 5) stays two passes: its 25 legs, `h` points apart, outnumber an L1 set's ways once
// `h` is a large power of two. On the M1 a fused radix-25 sweep in registers measured 1.5-2.3x slower
// than two radix-5 passes from 12,800 points (`h = 512`) up and gained a few percent only below
// 6,400; blocked through L1 (`h`-chunks of 16-64 points, both stages per chunk) it gained nothing.
#[inline(always)]
#[allow(clippy::needless_range_loop, clippy::too_many_arguments)]
unsafe fn pass_9<V: Lanes, D: FftDir, const ZP: bool>(
    buf: *mut Complex,
    total: usize,
    len: usize,
    leg: usize,
    tw: *const Complex,
    tw_in: *const Complex,
    (from, to): (usize, usize),
) {
    let h = leg / 3;
    debug_assert!(
        h * 3 == leg && h.is_multiple_of(V::N) && from <= to && to <= h && from.is_multiple_of(V::N) && to.is_multiple_of(V::N)
            && (!ZP || (!D::INV && total == len))
    );
    if from == to {
        return;
    }
    if V::pass_9_fast::<ZP>(buf, total, len, leg, tw, tw_in, (from, to), D::INV) {
        return;
    }
    let mut block = 0;
    while block < total {
        let base = buf.add(block);
        let mut j = from;
        while j < to {
            // `x[b][a]` is `p[b * leg + a * h]`: column `a` is an outer butterfly, row `b` an inner one.
            let p = base.add(j);
            let mut x = [[(V::splat(0.0), V::splat(0.0)); 3]; 3];
            for (b, row) in x.iter_mut().enumerate() {
                if !ZP || b < 2 {
                    *row = load_legs::<V, 3, false>(p.add(b * leg), h);
                }
            }
            if D::INV {
                for row in &mut x {
                    odd_bfly::<V, D, 3, false>(row, tw_in.add(j), h);
                }
            }
            for a in 0..3 {
                let mut col = [x[0][a], x[1][a], x[2][a]];
                odd_bfly::<V, D, 3, ZP>(&mut col, tw.add(a * h + j), leg);
                (x[0][a], x[1][a], x[2][a]) = (col[0], col[1], col[2]);
            }
            if !D::INV {
                for row in &mut x {
                    odd_bfly::<V, D, 3, false>(row, tw_in.add(j), h);
                }
            }
            for (b, row) in x.iter().enumerate() {
                store_legs(p.add(b * leg), h, row);
            }
            j += V::N;
        }
        if ZP {
            break;
        }
        block += len;
    }
}

type Sept<V> = ((V, V), (V, V), (V, V), (V, V), (V, V), (V, V), (V, V));

// Radix-7 butterfly core (`u_k = x_k + x_(7-k)`, `v_k = x_k - x_(7-k)`).
#[inline(always)]
#[allow(clippy::type_complexity)]
pub(crate) fn bfly7_core<V: Lanes, D: FftDir>(
    x0: (V, V),
    ((u1, u2, u3), (v1, v2, v3)): (((V, V), (V, V), (V, V)), ((V, V), (V, V), (V, V))),
) -> Sept<V> {
    let (c1, c2, c3) = (V::splat(R7_C1), V::splat(R7_C2), V::splat(R7_C3));
    let (s1, s2, s3) = if D::INV {
        (V::splat(R7_S1), V::splat(R7_S2), V::splat(R7_S3))
    } else {
        (V::splat(-R7_S1), V::splat(-R7_S2), V::splat(-R7_S3))
    };
    let y0 = cadd(cadd(x0, u1), cadd(u2, u3));

    let r1 = (
        c3.fmadd(u3.0, c2.fmadd(u2.0, c1.fmadd(u1.0, x0.0))),
        c3.fmadd(u3.1, c2.fmadd(u2.1, c1.fmadd(u1.1, x0.1))),
    );
    let r2 = (
        c1.fmadd(u3.0, c3.fmadd(u2.0, c2.fmadd(u1.0, x0.0))),
        c1.fmadd(u3.1, c3.fmadd(u2.1, c2.fmadd(u1.1, x0.1))),
    );
    let r3 = (
        c2.fmadd(u3.0, c1.fmadd(u2.0, c3.fmadd(u1.0, x0.0))),
        c2.fmadd(u3.1, c1.fmadd(u2.1, c3.fmadd(u1.1, x0.1))),
    );

    let q1 = (
        s3.fmadd(v3.0, s2.fmadd(v2.0, s1.vmul(v1.0))),
        s3.fmadd(v3.1, s2.fmadd(v2.1, s1.vmul(v1.1))),
    );
    let q2 = (
        s1.fnmadd(v3.0, s3.fnmadd(v2.0, s2.vmul(v1.0))),
        s1.fnmadd(v3.1, s3.fnmadd(v2.1, s2.vmul(v1.1))),
    );
    let q3 = (
        s2.fmadd(v3.0, s1.fnmadd(v2.0, s3.vmul(v1.0))),
        s2.fmadd(v3.1, s1.fnmadd(v2.1, s3.vmul(v1.1))),
    );

    let (iq1, iq2, iq3) = (cmul_pos_i(q1), cmul_pos_i(q2), cmul_pos_i(q3));
    (y0, cadd(r1, iq1), cadd(r2, iq2), cadd(r3, iq3), csub(r3, iq3), csub(r2, iq2), csub(r1, iq1))
}

#[inline(always)]
unsafe fn pass_7<V: Lanes, D: FftDir, const ZP: bool>(
    buf: *mut Complex,
    total: usize,
    len: usize,
    leg: usize,
    tw: *const Complex,
    (from, to): (usize, usize),
    t: &Tuning,
) {
    debug_assert!((to - from).is_multiple_of(V::N) && (!ZP || (!D::INV && total == len)));
    if from == to {
        return;
    }
    let far = V::N > 1 && t.prefetch_from.is_some_and(|f| leg >= f);
    if from.is_multiple_of(V::N)
        && V::pass_odd_fast::<7, ZP>(
            buf.add(from),
            total,
            len,
            leg,
            tw.add(from),
            to - from,
            D::INV,
            far.then_some(t.prefetch_ahead),
        )
    {
        return;
    }
    let mut block = 0;
    while block < total {
        let base = buf.add(block);
        let mut j = from;
        while j < to {
            if far {
                ask_legs(base, tw, 7, leg, j + t.prefetch_ahead);
            }
            let x0 = V::load_complex(base.add(j));
            let mut x1 = V::load_complex(base.add(leg + j));
            let mut x2 = V::load_complex(base.add(2 * leg + j));
            let mut x3 = V::load_complex(base.add(3 * leg + j));
            let w1 = V::load_complex(tw.add(j));
            let w2 = V::load_complex(tw.add(leg + j));
            let w3 = V::load_complex(tw.add(2 * leg + j));
            let w4 = V::load_complex(tw.add(3 * leg + j));
            let w5 = V::load_complex(tw.add(4 * leg + j));
            let w6 = V::load_complex(tw.add(5 * leg + j));
            let uv = if ZP {
                ((x1, x2, x3), (x1, x2, x3))
            } else {
                let mut x4 = V::load_complex(base.add(4 * leg + j));
                let mut x5 = V::load_complex(base.add(5 * leg + j));
                let mut x6 = V::load_complex(base.add(6 * leg + j));
                if D::INV {
                    x1 = cmul_conj(x1, w1);
                    x2 = cmul_conj(x2, w2);
                    x3 = cmul_conj(x3, w3);
                    x4 = cmul_conj(x4, w4);
                    x5 = cmul_conj(x5, w5);
                    x6 = cmul_conj(x6, w6);
                }
                ((cadd(x1, x6), cadd(x2, x5), cadd(x3, x4)), (csub(x1, x6), csub(x2, x5), csub(x3, x4)))
            };
            let (y0, mut y1, mut y2, mut y3, mut y4, mut y5, mut y6) = bfly7_core::<V, D>(x0, uv);
            if !D::INV {
                y1 = cmul(y1, w1);
                y2 = cmul(y2, w2);
                y3 = cmul(y3, w3);
                y4 = cmul(y4, w4);
                y5 = cmul(y5, w5);
                y6 = cmul(y6, w6);
            }
            V::store_complex(base.add(j), y0.0, y0.1);
            V::store_complex(base.add(leg + j), y1.0, y1.1);
            V::store_complex(base.add(2 * leg + j), y2.0, y2.1);
            V::store_complex(base.add(3 * leg + j), y3.0, y3.1);
            V::store_complex(base.add(4 * leg + j), y4.0, y4.1);
            V::store_complex(base.add(5 * leg + j), y5.0, y5.1);
            V::store_complex(base.add(6 * leg + j), y6.0, y6.1);
            j += V::N;
        }
        if ZP {
            break;
        }
        block += len;
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn stage_on<V: Lanes, D: FftDir, const ZP: bool>(
    buf: *mut Complex,
    total: usize,
    len: usize,
    leg: usize,
    radix: usize,
    tw: *const Complex,
    t: &Tuning,
) {
    macro_rules! run_pass {
        ($pass:ident $(, $arg:expr)?) => {{
            let whole = leg - leg % V::N;
            if whole > 0 { $pass::<V, D, ZP>(buf, total, len, leg, tw, (0, whole) $(, $arg)?); }
            if whole < leg { $pass::<f64, D, ZP>(buf, total, len, leg, tw, (whole, leg) $(, $arg)?); }
        }};
    }
    match radix {
        3 => run_pass!(pass_3),
        5 => run_pass!(pass_5, t),
        7 => run_pass!(pass_7, t),
        _ => unreachable!(),
    }
}

// The fused sweep's 17 streams (9 data legs, 6 outer and 2 inner twiddle legs, each table's legs `h`
// points apart like the data's) advance in step, so each table's distance from the data modulo the
// L1d set span (`V::PASS9_SET_SPAN`) never changes. Once the legs leave L1
// (`h > Lanes::PASS9_FREE_H`) and `16 h` is a multiple of the span, a table within `V::PASS9_GAP`
// bytes of the data shares its sets and the lines thrash. On the M1 (span 16 KiB: tables 4, 8 and
// 12 KiB off ran as fast as 2 KiB off) that cost 6-8% against two passes and up to 58% for a table
// 64-128 bytes behind the data; from 2 KiB either way the sweep saved 4-5% (`Lanes::PASS9_MAX_H`
// on `Neon`). AVX2+FMA's 4 KiB span and 512-byte gap are derived, not measured (on `Avx2`).
//
// Whether twiddle table `tw` lies at least `V::PASS9_GAP` bytes from the data at `x`, modulo
// `V::PASS9_SET_SPAN`.
#[inline(always)]
pub(crate) fn pass9_apart<V: Lanes>(x: *const Complex, tw: *const Complex) -> bool {
    let d = (tw as usize).wrapping_sub(x as usize) % V::PASS9_SET_SPAN;
    (V::PASS9_GAP..=V::PASS9_SET_SPAN - V::PASS9_GAP).contains(&d)
}

// Outer stage `s` runs fused with stage `s + 1` (`pass_9`) over the data at `x`: both radix 3,
// paired outermost first (9 = (3 3), 27 = (3 3) 3, 45 = 5 (3 3)), when the inner leg `h` is a whole
// number of `V` vectors (else, only on cores narrower than a vector, the stages run apart, which
// is bit-identical) and from `V::PASS9_MIN_H` to `V::PASS9_MAX_H` points, and past `V::PASS9_FREE_H`
// only when both tables are `pass9_apart` from the data.
#[inline(always)]
pub(crate) fn fused_pairs<V: Lanes>(tables: &StageTables<'_>, x: *const Complex) -> [bool; MAX_STAGES] {
    let mut fuse = [false; MAX_STAGES];
    #[cfg(all(test, feature = "std"))]
    let (apart, always) = {
        let mode = PAIRS_MODE.with(|m| m.get());
        (mode == PairsMode::Apart, mode == PairsMode::Always)
    };
    #[cfg(not(all(test, feature = "std")))]
    let (apart, always) = (false, false);
    if apart || V::PASS9_MAX_H == 0 {
        return fuse;
    }
    let mut s = 0;
    while s + 1 < MAX_STAGES {
        let ((radix, _, leg, tw), (inner, _, _, tw_in)) = (tables.outer[s], tables.outer[s + 1]);
        let h = leg / 3;
        let fits = || h <= V::PASS9_FREE_H || (pass9_apart::<V>(x, tw.as_ptr()) && pass9_apart::<V>(x, tw_in.as_ptr()));
        let within = (V::PASS9_MIN_H..=V::PASS9_MAX_H).contains(&h);
        if radix == 3 && inner == 3 && h.is_multiple_of(V::N) && (always || (within && fits())) {
            fuse[s] = true;
            s += 2;
        } else {
            s += 1;
        }
    }
    fuse
}

// Test-only choice of the fused pairs (`fused_pairs`) on this thread, like `cap_lanes`.
#[cfg(all(test, feature = "std"))]
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum PairsMode {
    // As in production.
    Tuned,
    // Every outer stage on its own, as before the fused pairs.
    Apart,
    // Every pair the backend can fuse (`PASS9_MAX_H > 0`, `h` whole vectors), at any leg or placement.
    Always,
}

#[cfg(all(test, feature = "std"))]
std::thread_local! {
    static PAIRS_MODE: core::cell::Cell<PairsMode> = const { core::cell::Cell::new(PairsMode::Tuned) };
}

#[cfg(all(test, feature = "std"))]
pub(crate) fn pairs_mode(mode: PairsMode) {
    PAIRS_MODE.with(|u| u.set(mode));
}

// The fused outer stages `s` and `s + 1` (`fused_pairs`).
#[inline(always)]
unsafe fn pair_on<V: Lanes, D: FftDir, const ZP: bool>(buf: *mut Complex, total: usize, tables: &StageTables<'_>, s: usize) {
    let ((radix, len, leg, tw), tw_in) = (tables.outer[s], tables.outer[s + 1].3.as_ptr());
    debug_assert!(radix == 3);
    pass_9::<V, D, ZP>(buf, total, len, leg, tw.as_ptr(), tw_in, (0, leg / 3));
}

#[inline(always)]
unsafe fn cores_on<V: Lanes, D: FftDir>(
    x: *mut Complex,
    n: usize,
    core: usize,
    top_rad2: *const Complex,
    core_even: *const Complex,
    t: &Tuning,
) {
    if core < 2 {
        return;
    }
    if V::N > 1 && core < 2 * V::N {
        let whole = n - n % (2 * V::N);
        if whole > 0 {
            narrow_tail::<V, D>(x, whole, core / 2);
        }
        let mut at = whole;
        while at < n {
            core_block::<f64, D>(x.add(at), core, top_rad2, core_even, t, false);
            at += core;
        }
        return;
    }
    // `core == 16` implies `n <= ODD_MAX * 16 = 720` (11.25 KiB < L1d), so run flat passes over `n`.
    if V::N > 1 && core == 16 {
        if V::N <= 4 {
            if !V::leaf_16_fast(x, n, D::INV) {
                if !D::INV {
                    double_layer::<V, D>(x, n, 4, core_even);
                    narrow_tail::<V, D>(x, n, 2);
                } else {
                    narrow_tail::<V, D>(x, n, 2);
                    double_layer::<V, D>(x, n, 4, core_even);
                }
            }
        } else {
            narrow_tail::<V, D>(x, n, 8);
        }
        return;
    }
    // Every block has one length, so its parity is chosen once: an even-log2 block's loop then
    // holds no odd-log2 code (whose fused radix-8 pass slows a loop over small blocks).
    let mut at = 0;
    if core.trailing_zeros().is_multiple_of(2) {
        while at < n {
            core_even_block::<V, D, false>(x.add(at), core, core_even, t, false);
            at += core;
        }
        return;
    }
    while at < n {
        core_block::<V, D>(x.add(at), core, top_rad2, core_even, t, false);
        at += core;
    }
}

#[inline(always)]
unsafe fn fft_on<V: Lanes, D: FftDir>(buf: &mut [Complex], tables: &StageTables<'_>, t: &Tuning, zp: bool) {
    let (x, n) = (buf.as_mut_ptr(), buf.len());
    let core = tables.core;
    let (top_rad2, core_even) = (tables.top_rad2.as_ptr(), tables.core_even.as_ptr());
    debug_assert!(core.is_power_of_two() && !n.is_power_of_two());

    let fuse = fused_pairs::<V>(tables, x);
    if D::INV {
        cores_on::<V, D>(x, n, core, top_rad2, core_even, t);
        // Innermost stage first; a fused pair `(s - 1, s)` runs when its inner stage `s` comes up.
        let mut s = MAX_STAGES;
        while s > 0 {
            s -= 1;
            if s > 0 && fuse[s - 1] {
                s -= 1;
                pair_on::<V, D, false>(x, n, tables, s);
            } else {
                let (radix, len, leg, tw) = tables.outer[s];
                if radix != 0 {
                    stage_on::<V, D, false>(x, n, len, leg, radix, tw.as_ptr(), t);
                }
            }
        }
        return;
    }
    let mut s = 0;
    while s < MAX_STAGES {
        let (radix, len, leg, tw) = tables.outer[s];
        if radix != 0 {
            // Only the outermost forward stage reads zero padding.
            match (fuse[s], zp && s == 0) {
                (true, true) => pair_on::<V, D, true>(x, n, tables, s),
                (true, false) => pair_on::<V, D, false>(x, n, tables, s),
                (false, true) => stage_on::<V, D, true>(x, n, len, leg, radix, tw.as_ptr(), t),
                (false, false) => stage_on::<V, D, false>(x, n, len, leg, radix, tw.as_ptr(), t),
            }
        }
        s += if fuse[s] { 2 } else { 1 };
    }
    cores_on::<V, D>(x, n, core, top_rad2, core_even, t);
}

by_arch!(pub(crate) fn transform_with_tables<D: FftDir>(buf: &mut [Complex], tables: &StageTables<'_>, t: &Tuning, zp: bool) => fft_on);

// --- Parallel single-transform: parallel top slabs -> thread-local depth-first sub-blocks ---

#[derive(Clone, Copy)]
struct BackendCaps {
    lanes: usize,
    top_radix8: bool,
    top_radix8_reach: u32,
    top_radix8_min_q: usize,
    fuse: [bool; MAX_STAGES],
}

#[inline(always)]
unsafe fn backend_caps_on<V: Lanes>(tables: Option<&StageTables<'_>>, x: *const Complex) -> BackendCaps {
    let fuse = match tables {
        Some(t) => fused_pairs::<V>(t, x),
        None => [false; MAX_STAGES],
    };
    BackendCaps {
        lanes: V::N,
        top_radix8: V::TOP_RADIX8,
        top_radix8_reach: V::TOP_RADIX8_REACH,
        top_radix8_min_q: V::TOP_RADIX8_MIN_Q,
        fuse,
    }
}

by_arch!(fn backend_caps<>(tables: Option<&StageTables<'_>>, x: *const Complex) -> BackendCaps => backend_caps_on);

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn pass_4_slab_on<V: Lanes, D: FftDir>(
    src: *const Complex,
    buf: *mut Complex,
    total: usize,
    block_len: usize,
    core_even: *const Complex,
    range: (usize, usize),
    zp: bool,
) {
    let q = block_len / 4;
    if !D::INV && zp {
        debug_assert_eq!(total, block_len);
        pass_4_range_io::<V, D, true>(src, buf, q, core_even, range);
        return;
    }
    let mut off = 0;
    while off < total {
        pass_4_range_io::<V, D, false>(src.add(off), buf.add(off), q, core_even, range);
        off += block_len;
    }
}

by_arch!(fn pass_4_slab_arch<D: FftDir>(src: *const Complex, buf: *mut Complex, total: usize, block_len: usize, core_even: *const Complex, range: (usize, usize), zp: bool) => pass_4_slab_on);

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn single_layer_slab_on<V: Lanes, D: FftDir>(
    src: *const Complex,
    buf: *mut Complex,
    total: usize,
    block_len: usize,
    top_rad2: *const Complex,
    range: (usize, usize),
    zp: bool,
) {
    let half = block_len / 2;
    let in_place = core::ptr::eq(src, buf as *const Complex);
    if !D::INV && zp {
        debug_assert_eq!(total, block_len);
        if in_place {
            single_layer::<V, D, true>(buf, half, top_rad2, range);
        } else if range.0 < range.1 {
            let (from, to) = range;
            let ps = [src.add(from), src.add(from)];
            let pd = [buf.add(from), buf.add(half + from)];
            pair_run::<V, D, true>(ps, pd, top_rad2.add(from), to - from);
        }
        return;
    }
    let mut off = 0;
    if in_place {
        while off < total {
            single_layer::<V, D, false>(buf.add(off), half, top_rad2, range);
            off += block_len;
        }
    } else if range.0 < range.1 {
        let (from, to) = range;
        while off < total {
            let (s, d) = (src.add(off), buf.add(off));
            let ps = [s.add(from), s.add(half + from)];
            let pd = [d.add(from), d.add(half + from)];
            pair_run::<V, D, false>(ps, pd, top_rad2.add(from), to - from);
            off += block_len;
        }
    }
}

by_arch!(fn single_layer_slab_arch<D: FftDir>(src: *const Complex, buf: *mut Complex, total: usize, block_len: usize, top_rad2: *const Complex, range: (usize, usize), zp: bool) => single_layer_slab_on);

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn top_pass_8_slab_on<V: Lanes, D: FftDir>(
    buf: *mut Complex,
    total: usize,
    block_len: usize,
    top_rad2: *const Complex,
    core_even: *const Complex,
    range: (usize, usize),
    zp: bool,
) {
    let q = block_len / 8;
    if !D::INV && zp {
        debug_assert_eq!(total, block_len);
        top_pass_8::<V, D, true>(buf, q, top_rad2, core_even, range);
        return;
    }
    let mut off = 0;
    while off < total {
        top_pass_8::<V, D, false>(buf.add(off), q, top_rad2, core_even, range);
        off += block_len;
    }
}

by_arch!(fn top_pass_8_slab_arch<D: FftDir>(buf: *mut Complex, total: usize, block_len: usize, top_rad2: *const Complex, core_even: *const Complex, range: (usize, usize), zp: bool) => top_pass_8_slab_on);

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn pass_16_slab_on<V: Lanes, D: FftDir>(
    src: *const Complex,
    buf: *mut Complex,
    total: usize,
    block_len: usize,
    core_even: *const Complex,
    range: (usize, usize),
    zp: bool,
) {
    let q = block_len / 16;
    let mut tile = core::mem::MaybeUninit::<ParSweep16Buf>::uninit();
    let tile_ptr = tile.as_mut_ptr() as *mut Complex;
    if !D::INV && zp {
        debug_assert_eq!(total, block_len);
        pass_16_range::<V, D, true>(src, buf, q, core_even, range, tile_ptr);
        return;
    }
    let mut off = 0;
    while off < total {
        pass_16_range::<V, D, false>(src.add(off), buf.add(off), q, core_even, range, tile_ptr);
        off += block_len;
    }
}

by_arch!(fn pass_16_slab_arch<D: FftDir>(src: *const Complex, buf: *mut Complex, total: usize, block_len: usize, core_even: *const Complex, range: (usize, usize), zp: bool) => pass_16_slab_on);

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn pass_8_slab_on<V: Lanes, D: FftDir>(
    src: *const Complex,
    buf: *mut Complex,
    total: usize,
    block_len: usize,
    top_rad2: *const Complex,
    core_even: *const Complex,
    range: (usize, usize),
    zp: bool,
) {
    let q = block_len / 8;
    let mut tile = core::mem::MaybeUninit::<ParSweep8Buf>::uninit();
    let tile_ptr = tile.as_mut_ptr() as *mut Complex;
    if !D::INV && zp {
        debug_assert_eq!(total, block_len);
        pass_8_range::<V, D, true>(src, buf, q, top_rad2, core_even, range, tile_ptr);
        return;
    }
    let mut off = 0;
    while off < total {
        pass_8_range::<V, D, false>(src.add(off), buf.add(off), q, top_rad2, core_even, range, tile_ptr);
        off += block_len;
    }
}

by_arch!(fn pass_8_slab_arch<D: FftDir>(src: *const Complex, buf: *mut Complex, total: usize, block_len: usize, top_rad2: *const Complex, core_even: *const Complex, range: (usize, usize), zp: bool) => pass_8_slab_on);

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn stage_slab_on<V: Lanes, D: FftDir>(
    buf: *mut Complex,
    total: usize,
    len: usize,
    leg: usize,
    radix: usize,
    tw: *const Complex,
    range: (usize, usize),
    t: &Tuning,
    zp: bool,
) {
    match (radix, !D::INV && zp) {
        (3, true) => pass_3::<V, D, true>(buf, total, len, leg, tw, range),
        (3, false) => pass_3::<V, D, false>(buf, total, len, leg, tw, range),
        (5, true) => pass_5::<V, D, true>(buf, total, len, leg, tw, range, t),
        (5, false) => pass_5::<V, D, false>(buf, total, len, leg, tw, range, t),
        (7, true) => pass_7::<V, D, true>(buf, total, len, leg, tw, range, t),
        (7, false) => pass_7::<V, D, false>(buf, total, len, leg, tw, range, t),
        _ => unreachable!(),
    }
}

by_arch!(fn stage_slab_arch<D: FftDir>(buf: *mut Complex, total: usize, len: usize, leg: usize, radix: usize, tw: *const Complex, range: (usize, usize), t: &Tuning, zp: bool) => stage_slab_on);

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn pass_9_slab_on<V: Lanes, D: FftDir>(
    buf: *mut Complex,
    total: usize,
    len: usize,
    leg: usize,
    tw: *const Complex,
    tw_in: *const Complex,
    range: (usize, usize),
    zp: bool,
) {
    if !D::INV && zp {
        pass_9::<V, D, true>(buf, total, len, leg, tw, tw_in, range);
    } else {
        pass_9::<V, D, false>(buf, total, len, leg, tw, tw_in, range);
    }
}

by_arch!(fn pass_9_slab_arch<D: FftDir>(buf: *mut Complex, total: usize, len: usize, leg: usize, tw: *const Complex, tw_in: *const Complex, range: (usize, usize), zp: bool) => pass_9_slab_on);

#[inline(always)]
unsafe fn sub_stages_on<V: Lanes, D: FftDir>(
    buf: &mut [Complex],
    tables: &StageTables<'_>,
    start_stage: usize,
    fuse: [bool; MAX_STAGES],
    t: &Tuning,
) {
    let (x, n) = (buf.as_mut_ptr(), buf.len());
    let core = tables.core;
    let (top_rad2, core_even) = (tables.top_rad2.as_ptr(), tables.core_even.as_ptr());
    if D::INV {
        cores_on::<V, D>(x, n, core, top_rad2, core_even, t);
        let mut s = MAX_STAGES;
        while s > start_stage {
            s -= 1;
            if s > start_stage && fuse[s - 1] {
                s -= 1;
                pair_on::<V, D, false>(x, n, tables, s);
            } else {
                let (radix, len, leg, tw) = tables.outer[s];
                if radix != 0 {
                    stage_on::<V, D, false>(x, n, len, leg, radix, tw.as_ptr(), t);
                }
            }
        }
        return;
    }
    let mut s = start_stage;
    while s < MAX_STAGES {
        let (radix, len, leg, tw) = tables.outer[s];
        if radix != 0 {
            if fuse[s] {
                pair_on::<V, D, false>(x, n, tables, s);
            } else {
                stage_on::<V, D, false>(x, n, len, leg, radix, tw.as_ptr(), t);
            }
        }
        s += if fuse[s] { 2 } else { 1 };
    }
    cores_on::<V, D>(x, n, core, top_rad2, core_even, t);
}

by_arch!(fn sub_stages_arch<D: FftDir>(buf: &mut [Complex], tables: &StageTables<'_>, start_stage: usize, fuse: [bool; MAX_STAGES], t: &Tuning) => sub_stages_on);

const MAX_PEELED: usize = 8;

#[derive(Clone, Copy)]
enum PeeledKind {
    Pass4,
    Pass16,
    SingleLayer,
    TopPass8,
    Pass8,
    Odd { radix: usize, tw: SendPtr<Complex> },
    Pass9 { tw: SendPtr<Complex>, tw_in: SendPtr<Complex> },
}

#[derive(Clone, Copy)]
struct PeeledStage {
    kind: PeeledKind,
    blocks: usize,
    block_len: usize,
    cols: usize,
    zp: bool,
}

impl PeeledStage {
    const EMPTY: Self = PeeledStage { kind: PeeledKind::Pass4, blocks: 0, block_len: 0, cols: 0, zp: false };
}

#[inline(always)]
fn want_more_blocks(blocks: usize, workers: usize, steal: bool) -> bool {
    let target = if steal { workers.saturating_mul(2) } else { workers };
    blocks < target || (!blocks.is_multiple_of(workers) && blocks < 2 * workers)
}

#[inline(always)]
fn can_peel_cols(blocks: usize, cols: usize, next_block_len: usize, lanes: usize, min_subblock: usize) -> bool {
    cols.is_multiple_of(PAR_SLAB_ALIGN)
        && next_block_len >= 2 * lanes
        && if blocks == 1 {
            cols >= 2 * PAR_SLAB_ALIGN
        } else {
            cols >= PAR_SLAB_ALIGN && next_block_len >= min_subblock
        }
}

#[inline(always)]
fn peel_min_subblock(t: &Tuning) -> usize {
    ((1usize << leaf_log(t)) / 4).max(64)
}

// Effective concurrent workers across parallel sibling transforms (e.g. `par::join` pairing splits
// `effective_threads(t)` into two sub-budgets `budget`, so `effective / budget` restores total
// pool concurrency while preserving graduation when `workers < budget`).
#[inline(always)]
fn peel_steal(workers: usize, budget: usize, t: &Tuning) -> bool {
    let eff = par::effective_threads(t);
    let siblings = (eff / budget.max(1)).max(1);
    let active = workers.saturating_mul(siblings).min(eff);
    par::should_steal(active)
}

// Never pass more workers to the leaf `for_each_chunk_mut` pass than `blocks`, and on a
// heterogeneous pool (`steal`) avoid assigning 1 indivisible block per worker when
// `blocks < 2 * workers`.
#[inline(always)]
fn leaf_pass_schedule(blocks: usize, workers: usize, steal: bool) -> (usize, bool) {
    let capped = workers.min(blocks).max(1);
    if steal && blocks < capped.saturating_mul(2) {
        ((blocks / 2).max(1), false)
    } else {
        (capped, steal)
    }
}

struct PeelPlan {
    stages: [PeeledStage; MAX_PEELED],
    count: usize,
    blocks: usize,
    block_len: usize,
    zp: bool,
}

impl PeelPlan {
    #[inline(always)]
    fn new(n: usize, zp: bool) -> Self {
        PeelPlan { stages: [PeeledStage::EMPTY; MAX_PEELED], count: 0, blocks: 1, block_len: n, zp }
    }

    #[inline(always)]
    fn push(&mut self, kind: PeeledKind, factor: usize, cols: usize) {
        debug_assert_eq!(self.block_len, factor * cols);
        self.stages[self.count] =
            PeeledStage { kind, blocks: self.blocks, block_len: self.block_len, cols, zp: self.zp };
        self.count += 1;
        self.blocks *= factor;
        self.block_len = cols;
        self.zp = false;
    }

    #[inline(always)]
    fn stages(&self) -> &[PeeledStage] {
        &self.stages[..self.count]
    }

    fn plan_pow2(&mut self, workers: usize, caps: BackendCaps, min_subblock: usize, t: &Tuning, steal: bool) {
        let balance_min = min_subblock.max(1usize << leaf_log(t));
        let min_blocks = if steal {
            workers.max(par::pool_threads()).saturating_mul(2)
        } else {
            workers
        };
        let effective_min = |blocks: usize| if blocks >= min_blocks { balance_min } else { min_subblock };
        let need_blocks = |blocks: usize| blocks < min_blocks || want_more_blocks(blocks, workers, steal);
        if !self.block_len.trailing_zeros().is_multiple_of(2)
            && need_blocks(self.blocks)
            && self.count < MAX_PEELED
        {
            let half = self.block_len / 2;
            let near_leaf = half.trailing_zeros() <= leaf_log(t) + caps.top_radix8_reach;
            let use_top8 =
                caps.top_radix8 && self.block_len / 8 >= min_q(caps.lanes).max(caps.top_radix8_min_q) && near_leaf;
            let min_sub = effective_min(self.blocks);
            if use_top8 {
                let q = self.block_len / 8;
                if !can_peel_cols(self.blocks, q, q, caps.lanes, min_sub) {
                    return;
                }
                self.push(PeeledKind::TopPass8, 8, q);
            } else if need_blocks(self.blocks * 2)
                && self.block_len >= 128
                && can_peel_cols(self.blocks, self.block_len / 8, self.block_len / 8, caps.lanes, min_sub)
            {
                self.push(PeeledKind::Pass8, 8, self.block_len / 8);
            } else {
                if !can_peel_cols(self.blocks, half, half, caps.lanes, min_sub) {
                    return;
                }
                self.push(PeeledKind::SingleLayer, 2, half);
            }
        }
        while self.block_len.trailing_zeros().is_multiple_of(2)
            && self.block_len >= 64
            && need_blocks(self.blocks)
            && self.count < MAX_PEELED
        {
            let min_sub = effective_min(self.blocks);
            // Fuse two consecutive peeled Pass4 stages into one L1-skewed Pass16 sweep (halving DRAM
            // sweeps and barriers on large transforms).
            if self.block_len >= 256 && need_blocks(self.blocks * 4) {
                let q16 = self.block_len / 16;
                if can_peel_cols(self.blocks, q16, q16, caps.lanes, effective_min(self.blocks * 4)) {
                    self.push(PeeledKind::Pass16, 16, q16);
                    continue;
                }
            }
            let q = self.block_len / 4;
            if !can_peel_cols(self.blocks, q, q, caps.lanes, min_sub) {
                break;
            }
            self.push(PeeledKind::Pass4, 4, q);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_peeled_stage_io<D: FftDir>(
    src_opt: Option<SendPtr<Complex>>,
    buf: &mut [Complex],
    stage: PeeledStage,
    top_rad2: SendPtr<Complex>,
    core_even: SendPtr<Complex>,
    t: &Tuning,
    workers: usize,
    steal: bool,
) {
    debug_assert!(stage.cols.is_multiple_of(PAR_SLAB_ALIGN) && stage.blocks * stage.block_len == buf.len());
    let slab_count = stage.cols / PAR_SLAB_ALIGN;
    let total_slabs = stage.blocks * slab_count;
    let ptr = SendMutPtr(buf.as_mut_ptr());
    let src_ptr = src_opt.unwrap_or(SendPtr(buf.as_ptr()));
    par::for_each_range_grain_if(total_slabs, workers, 8, steal, |_, lo, hi| {
        let mut cur = lo;
        while cur < hi {
            let blk = cur / slab_count;
            let s_lo = cur % slab_count;
            let s_hi = slab_count.min(s_lo + (hi - cur));
            let (offset, span, range, advance) = if s_lo == 0 && s_hi == slab_count {
                let full = (hi - cur) / slab_count;
                (blk * stage.block_len, full * stage.block_len, (0, stage.cols), full * slab_count)
            } else {
                (blk * stage.block_len, stage.block_len, (s_lo * PAR_SLAB_ALIGN, s_hi * PAR_SLAB_ALIGN), s_hi - s_lo)
            };
            // SAFETY: workers receive disjoint `(blk, slab)` partitions covering `0..total_slabs`,
            // so all touched addresses across legs are disjoint and in bounds of `buf` (and `src`
            // when `src_opt` is `Some`, which only runs on `stage.blocks == 1`, so `offset == 0`).
            let base = unsafe { ptr.get().add(offset) };
            let src_base = unsafe { src_ptr.get().add(offset) };
            match stage.kind {
                PeeledKind::Pass4 => pass_4_slab_arch::<D>(src_base, base, span, stage.block_len, core_even.get(), range, stage.zp),
                PeeledKind::Pass16 => pass_16_slab_arch::<D>(src_base, base, span, stage.block_len, core_even.get(), range, stage.zp),
                PeeledKind::SingleLayer => single_layer_slab_arch::<D>(src_base, base, span, stage.block_len, top_rad2.get(), range, stage.zp),
                PeeledKind::TopPass8 => {
                    debug_assert!(src_opt.is_none());
                    top_pass_8_slab_arch::<D>(base, span, stage.block_len, top_rad2.get(), core_even.get(), range, stage.zp)
                }
                PeeledKind::Pass8 => {
                    pass_8_slab_arch::<D>(src_base, base, span, stage.block_len, top_rad2.get(), core_even.get(), range, stage.zp)
                }
                PeeledKind::Odd { radix, tw } => {
                    debug_assert!(src_opt.is_none());
                    stage_slab_arch::<D>(base, span, stage.block_len, stage.cols, radix, tw.get(), range, t, stage.zp)
                }
                PeeledKind::Pass9 { tw, tw_in } => {
                    debug_assert!(src_opt.is_none());
                    pass_9_slab_arch::<D>(base, span, stage.block_len, stage.block_len / 3, tw.get(), tw_in.get(), range, stage.zp)
                }
            }
            cur += advance;
        }
    });
}

#[allow(clippy::too_many_arguments)]
fn run_peeled_stage<D: FftDir>(
    buf: &mut [Complex],
    stage: PeeledStage,
    top_rad2: SendPtr<Complex>,
    core_even: SendPtr<Complex>,
    t: &Tuning,
    workers: usize,
    steal: bool,
) {
    run_peeled_stage_io::<D>(None, buf, stage, top_rad2, core_even, t, workers, steal);
}

#[allow(clippy::too_many_arguments)]
fn run_peeled_plan<D: FftDir>(
    buf: &mut [Complex],
    plan: &PeelPlan,
    top_rad2: SendPtr<Complex>,
    core_even: SendPtr<Complex>,
    t: &Tuning,
    workers: usize,
    steal: bool,
    run_sub: impl Fn(&mut [Complex]) + Send + Sync,
) {
    let (leaf_workers, leaf_steal) = leaf_pass_schedule(plan.blocks, workers, steal);
    par::enter(true, || {
        if !D::INV {
            for &stage in plan.stages() {
                run_peeled_stage::<D>(buf, stage, top_rad2, core_even, t, workers, steal);
            }
            par::for_each_chunk_mut(buf, plan.block_len, leaf_workers, leaf_steal, run_sub);
        } else {
            par::for_each_chunk_mut(buf, plan.block_len, leaf_workers, leaf_steal, run_sub);
            for &stage in plan.stages().iter().rev() {
                run_peeled_stage::<D>(buf, stage, top_rad2, core_even, t, workers, steal);
            }
        }
    });
}

// Above 131,072 points (`2 MiB`), out-of-place `Pass16` touches 32 concurrent strided streams
// (`16` read + `16` cold RFO write streams at >= 256 KiB stride), thrashing 4-way L2 and DRAM
// prefetching more than the linear copy it saves. Within L3 (`<= 131,072` points), out-of-place
// Stage 0 cleanly eliminates the `load_complex_padded_par` pass and barrier.
const OOP_MAX_POINTS: usize = 131_072;

// Parallel forward power-of-two transform reading directly from disjoint `src` in Stage 0 (skipping
// `load_complex_padded_par`'s full-buffer copy and barrier in `Convolution::mul`/`sqr`). Returns
// `true` if executed, or `false` when the caller should load into `dst` and call `core_2_par`.
#[inline(never)]
pub(crate) fn core_2_forward_oop_par(
    src: &[Complex],
    dst: &mut [Complex],
    top_rad2: &[Complex],
    core_even: &[Complex],
    t: &Tuning,
    zp: bool,
    budget: usize,
) -> bool {
    let n = dst.len();
    if n > OOP_MAX_POINTS {
        return false;
    }
    let expected = if zp { n / 2 } else { n };
    if src.len() != expected {
        return false;
    }
    let workers = par::fft_workers(n, budget, t);
    if workers <= 1 {
        return false;
    }
    let steal = peel_steal(workers, budget, t);
    let caps = backend_caps(None, dst.as_ptr());
    let min_subblock = peel_min_subblock(t);
    let mut plan = PeelPlan::new(n, zp);
    plan.plan_pow2(workers, caps, min_subblock, t, steal);
    let stages = plan.stages();
    if stages.is_empty()
        || !matches!(
            stages[0].kind,
            PeeledKind::Pass4 | PeeledKind::Pass16 | PeeledKind::Pass8 | PeeledKind::SingleLayer
        )
    {
        return false;
    }
    let (r2, ce) = (SendPtr(top_rad2.as_ptr()), SendPtr(core_even.as_ptr()));
    let src_p = SendPtr(src.as_ptr());
    let (leaf_workers, leaf_steal) = leaf_pass_schedule(plan.blocks, workers, steal);
    par::enter(true, || {
        run_peeled_stage_io::<super::twiddles::FftForward>(Some(src_p), dst, stages[0], r2, ce, t, workers, steal);
        for &stage in &stages[1..] {
            run_peeled_stage::<super::twiddles::FftForward>(dst, stage, r2, ce, t, workers, steal);
        }
        par::for_each_chunk_mut(dst, plan.block_len, leaf_workers, leaf_steal, |blk| {
            core_2::<super::twiddles::FftForward>(blk, top_rad2, core_even, t, false)
        });
    });
    true
}

pub(crate) fn core_2_par<D: FftDir>(
    buf: &mut [Complex],
    top_rad2: &[Complex],
    core_even: &[Complex],
    t: &Tuning,
    zp: bool,
    budget: usize,
) {
    let n = buf.len();
    let workers = par::fft_workers(n, budget, t);
    if workers <= 1 {
        return core_2::<D>(buf, top_rad2, core_even, t, zp);
    }
    let steal = peel_steal(workers, budget, t);
    let caps = backend_caps(None, buf.as_ptr());
    let min_subblock = peel_min_subblock(t);
    let mut plan = PeelPlan::new(n, !D::INV && zp);
    plan.plan_pow2(workers, caps, min_subblock, t, steal);
    if plan.count == 0 {
        return core_2::<D>(buf, top_rad2, core_even, t, zp);
    }
    let (r2, ce) = (SendPtr(top_rad2.as_ptr()), SendPtr(core_even.as_ptr()));
    run_peeled_plan::<D>(buf, &plan, r2, ce, t, workers, steal, |blk| {
        core_2::<D>(blk, top_rad2, core_even, t, false)
    });
}

pub(crate) fn transform_with_tables_par<D: FftDir>(
    buf: &mut [Complex],
    tables: &StageTables<'_>,
    t: &Tuning,
    zp: bool,
    budget: usize,
) {
    let n = buf.len();
    let workers = par::fft_workers(n, budget, t);
    if workers <= 1 {
        return transform_with_tables::<D>(buf, tables, t, zp);
    }
    let steal = peel_steal(workers, budget, t);
    let caps = backend_caps(Some(tables), buf.as_ptr());
    let min_subblock = peel_min_subblock(t);
    let mut plan = PeelPlan::new(n, !D::INV && zp);
    let mut start_stage = 0;
    while start_stage < MAX_STAGES && want_more_blocks(plan.blocks, workers, steal) && plan.count < MAX_PEELED {
        let (radix, _len, leg, tw) = tables.outer[start_stage];
        if radix == 0 {
            break;
        }
        if caps.fuse[start_stage] {
            let h = leg / 3;
            if !can_peel_cols(plan.blocks, h, h, caps.lanes, min_subblock) {
                break;
            }
            let tw_in = tables.outer[start_stage + 1].3;
            plan.push(PeeledKind::Pass9 { tw: SendPtr(tw.as_ptr()), tw_in: SendPtr(tw_in.as_ptr()) }, 9, h);
            start_stage += 2;
        } else {
            if !can_peel_cols(plan.blocks, leg, leg, caps.lanes, min_subblock) {
                break;
            }
            plan.push(PeeledKind::Odd { radix, tw: SendPtr(tw.as_ptr()) }, radix, leg);
            start_stage += 1;
        }
    }
    while start_stage < MAX_STAGES && tables.outer[start_stage].0 == 0 {
        start_stage += 1;
    }
    if start_stage == MAX_STAGES {
        plan.plan_pow2(workers, caps, min_subblock, t, steal);
    }
    if plan.count == 0 {
        return transform_with_tables::<D>(buf, tables, t, zp);
    }
    let (r2, ce) = (SendPtr(tables.top_rad2.as_ptr()), SendPtr(tables.core_even.as_ptr()));
    run_peeled_plan::<D>(buf, &plan, r2, ce, t, workers, steal, |blk| {
        if start_stage == MAX_STAGES {
            core_2::<D>(blk, tables.top_rad2, tables.core_even, t, false);
        } else {
            sub_stages_arch::<D>(blk, tables, start_stage, caps.fuse, t);
        }
    });
}
