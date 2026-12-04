//! In-place complex FFT kernels: outer radix-3 (up to twice = radix-9), radix-5, and radix-7
//! stages over a power-of-two radix-4/radix-2 core with depth-first cache blocking.
//!
//! Forward is decimation-in-frequency (DIF) into stages' order; backward is its exact conjugate
//! transpose (DIT on the conjugate roots). Backward after forward is `n * x` in natural order with
//! no bit-reversal pass and no inverse table.

use super::simd::{
    ahead, by_arch, cadd, cmul, cmul_conj, cmul_neg_i, cmul_pos_i, csub, Complex, Lanes, MAX_LANES,
};
use super::size::{size_parts, FFT_ODD_PARTS};
use super::twiddles::{FftDir, FftTwiddles, MAX_STAGES};
use super::Tuning;

// -----------------------------------------------------------------------------
// Compile-time trig constants for small butterflies (full IEEE-754 precision)
// -----------------------------------------------------------------------------

// Radix-3: cos(2pi/3) = -1/2 (exact), sin(2pi/3) = sqrt(3)/2.
const R3_S1: f64 = 0.866_025_403_784_438_6; // sqrt(3) / 2

// Radix-5 (Winograd): c1 = -1/4 (exact), c2 = sqrt(5)/4, s1 = sin(2pi/5), s2 = sin(4pi/5).
const R5_C2: f64 = 0.559_016_994_374_947_5; // sqrt(5) / 4
const R5_S1: f64 = 0.951_056_516_295_153_5; // sin(2pi / 5)
const R5_S2: f64 = 0.587_785_252_292_473_1; // sin(4pi / 5)

// Radix-7: cos(2pi k/7) and sin(2pi k/7) for k = 1, 2, 3.
const R7_C1: f64 = 0.623_489_801_858_733_5; // cos(2pi / 7)
const R7_C2: f64 = -0.222_520_933_956_314_4; // cos(4pi / 7)
const R7_C3: f64 = -0.900_968_867_902_419_1; // cos(6pi / 7)
const R7_S1: f64 = 0.781_831_482_468_029_8; // sin(2pi / 7)
const R7_S2: f64 = 0.974_927_912_181_823_6; // sin(4pi / 7)
const R7_S3: f64 = 0.433_883_739_117_558_1; // sin(6pi / 7)

// Narrow-layer compile-time roots: w_{2H}^j = e^(-2 pi i j / (2H)) for H = 2, 4, 8.
const SQRT1_2: f64 = core::f64::consts::FRAC_1_SQRT_2;
const ROOT4: [Complex; 2] = [Complex::new(1.0, 0.0), Complex::new(0.0, -1.0)];
const ROOT8: [Complex; 4] = [
    Complex::new(1.0, 0.0),
    Complex::new(SQRT1_2, -SQRT1_2),
    Complex::new(0.0, -1.0),
    Complex::new(-SQRT1_2, -SQRT1_2),
];
const COS_PI_8: f64 = 0.923_879_532_511_286_7;
const SIN_PI_8: f64 = 0.382_683_432_365_089_8;
const ROOT16: [Complex; 8] = [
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

// -----------------------------------------------------------------------------
// Public (`dev`) complex transform & reordering tools
// -----------------------------------------------------------------------------

/// In-place complex FFT of `buf`: forward (`FftForward`) leaves `X[k] = sum x[j] w^(j k)` in
/// stages' order (`fft_natural_order` puts it in frequency order); backward (`FftBackward`) takes
/// stages' order and returns the scaled inverse (`1/n`).
pub fn fft<D: FftDir>(buf: &mut [Complex], tw: &impl FftTwiddles, tuning: &Tuning) {
    let n = buf.len();
    if n < 2 {
        return;
    }
    transform::<D>(buf, tw, tuning);
    if D::INV {
        scale_complex_slice(buf, n);
    }
}

/// Unscaled in-place DIF/DIT transform network used directly by convolutions and spectra.
#[doc(hidden)]
pub fn transform<D: FftDir>(buf: &mut [Complex], tw: &impl FftTwiddles, tuning: &Tuning) {
    let n = buf.len();
    if n < 2 {
        return;
    }
    let knobs = Knobs::of(tuning);
    if n.is_power_of_two() {
        return core_2::<D>(buf, tw.top_rad2(), tw.core_even(), knobs);
    }
    fft_serial::<D>(buf, &StageTables::of(n, tw), knobs);
}

#[inline(always)]
unsafe fn scale_slice_on<V: Lanes>(buf: &mut [Complex], n: usize) {
    let len = buf.len();
    let ptr = buf.as_mut_ptr();
    let whole = len - len % V::N;
    if n.is_power_of_two() {
        let inv = V::splat(1.0 / n as f64);
        let mut i = 0;
        while i < whole {
            let (re, im) = V::load_complex(ptr.add(i));
            V::store_complex(ptr.add(i), re.vmul(inv), im.vmul(inv));
            i += V::N;
        }
        let inv_s = 1.0 / n as f64;
        while i < len {
            *ptr.add(i) = (*ptr.add(i)).scale(inv_s);
            i += 1;
        }
    } else {
        let div = V::splat(n as f64);
        let mut i = 0;
        while i < whole {
            let (re, im) = V::load_complex(ptr.add(i));
            V::store_complex(ptr.add(i), re.vdiv(div), im.vdiv(div));
            i += V::N;
        }
        let div_s = n as f64;
        while i < len {
            let c = *ptr.add(i);
            *ptr.add(i) = Complex { re: c.re / div_s, im: c.im / div_s };
            i += 1;
        }
    }
}

by_arch!(pub(crate) fn scale_complex_slice<>(buf: &mut [Complex], n: usize) => scale_slice_on);

// -----------------------------------------------------------------------------
// Frequency mapping and in-place reordering (`fft_natural_order`, `FftSpectrum`)
// -----------------------------------------------------------------------------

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

pub(crate) const ODD_MAX: usize = 9;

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
        *slot = i.reverse_bits() >> (usize::BITS - side);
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
    let asks = super::reaches(t.tile_ask_from, size_of::<T>() << (2 * side + mid));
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

// -----------------------------------------------------------------------------
// Butterflies & core passes (generic over `V: Lanes` and `D: FftDir`)
// -----------------------------------------------------------------------------

#[derive(Clone, Copy)]
pub(crate) struct Knobs {
    leaf_log: u32,
    prefetch_from: Option<usize>,
    prefetch_ahead: usize,
}

impl Knobs {
    #[inline(always)]
    fn of(t: &Tuning) -> Self {
        Knobs { leaf_log: t.leaf_log, prefetch_from: t.prefetch_from, prefetch_ahead: t.prefetch_ahead }
    }
}

#[derive(Clone, Copy)]
struct StageTables<'a> {
    outer: [(usize, &'a [Complex]); MAX_STAGES],
    top_rad2: &'a [Complex],
    core_even: &'a [Complex],
}

impl<'a> StageTables<'a> {
    fn of(mut n: usize, tw: &'a impl FftTwiddles) -> Self {
        let mut outer: [(usize, &[Complex]); MAX_STAGES] = [(0, &[]); MAX_STAGES];
        let mut at = 0;
        while n > 1 && fft_radix(n) != 2 {
            let radix = fft_radix(n);
            outer[at] = (radix, tw.stage(radix, n));
            at += 1;
            n /= radix;
        }
        StageTables { outer, top_rad2: tw.top_rad2(), core_even: tw.core_even() }
    }
}

// Radix-2 butterflies.
#[inline(always)]
fn dif2<V: Lanes>(x: (V, V), y: (V, V), w: (V, V)) -> ((V, V), (V, V)) {
    (cadd(x, y), cmul(csub(x, y), w))
}

#[inline(always)]
fn dit2<V: Lanes>(x: (V, V), y: (V, V), w: (V, V)) -> ((V, V), (V, V)) {
    let b = cmul_conj(y, w);
    (cadd(x, b), csub(x, b))
}

#[inline(always)]
fn unit2<V: Lanes>(x: (V, V), y: (V, V)) -> ((V, V), (V, V)) {
    (cadd(x, y), csub(x, y))
}

// Single wide radix-2 layer of half-size `h` (top layer for odd-log2 cores).
#[inline(always)]
unsafe fn single_layer<V: Lanes, D: FftDir>(x: *mut Complex, m: usize, h: usize, tw: *const Complex) {
    debug_assert!(h >= V::N && h.is_multiple_of(V::N));
    let mut k = 0;
    while k < m {
        let (a_ptr, b_ptr) = (x.add(k), x.add(k + h));
        let mut j = 0;
        while j < h {
            let a = V::load_complex(a_ptr.add(j));
            let b = V::load_complex(b_ptr.add(j));
            let w = V::load_complex(tw.add(j));
            let (u, v) = if D::INV { dit2(a, b, w) } else { dif2(a, b, w) };
            V::store_complex(a_ptr.add(j), u.0, u.1);
            V::store_complex(b_ptr.add(j), v.0, v.1);
            j += V::N;
        }
        k += 2 * h;
    }
}

// True 3-multiply radix-4 pass over four quarters of `q` points (`q >= V::N`).
// Preserves exact bit-reversed order of two radix-2 layers while saving 25% of twiddle multiplies.
#[inline(always)]
unsafe fn pass_4<V: Lanes, D: FftDir>(x: *mut Complex, q: usize, core_even: *const Complex) {
    debug_assert!(q >= V::N && q.is_multiple_of(V::N));
    let w1_ptr = core_even.add(q - 1);
    let w2_ptr = w1_ptr.add(q);
    let w3_ptr = w2_ptr.add(q);
    let (p0, p1, p2, p3) = (x, x.add(q), x.add(2 * q), x.add(3 * q));
    let mut j = 0;
    while j < q {
        let x0 = V::load_complex(p0.add(j));
        let x1 = V::load_complex(p1.add(j));
        let x2 = V::load_complex(p2.add(j));
        let x3 = V::load_complex(p3.add(j));
        let w1 = V::load_complex(w1_ptr.add(j));
        let w2 = V::load_complex(w2_ptr.add(j));
        let w3 = V::load_complex(w3_ptr.add(j));
        let (y0, y1, y2, y3) = if !D::INV {
            let t0 = cadd(x0, x2);
            let t2 = csub(x0, x2);
            let t1 = cadd(x1, x3);
            let t3 = cmul_neg_i(csub(x1, x3));
            (
                cadd(t0, t1),
                cmul(csub(t0, t1), w2),
                cmul(cadd(t2, t3), w1),
                cmul(csub(t2, t3), w3),
            )
        } else {
            let a0 = x0;
            let a1 = cmul_conj(x1, w2);
            let a2 = cmul_conj(x2, w1);
            let a3 = cmul_conj(x3, w3);
            let t0 = cadd(a0, a1);
            let t1 = csub(a0, a1);
            let t2 = cadd(a2, a3);
            let t3 = cmul_pos_i(csub(a2, a3));
            (cadd(t0, t2), cadd(t1, t3), csub(t0, t2), csub(t1, t3))
        };
        V::store_complex(p0.add(j), y0.0, y0.1);
        V::store_complex(p1.add(j), y1.0, y1.1);
        V::store_complex(p2.add(j), y2.0, y2.1);
        V::store_complex(p3.add(j), y3.0, y3.1);
        j += V::N;
    }
}

#[inline(always)]
unsafe fn double_layer<V: Lanes, D: FftDir>(x: *mut Complex, m: usize, q: usize, core_even: *const Complex) {
    let mut k = 0;
    while k < m {
        pass_4::<V, D>(x.add(k), q, core_even);
        k += 4 * q;
    }
}

// -----------------------------------------------------------------------------
// Narrow layers (`H <= V::N`): all remaining layers in registers, zero table loads
// -----------------------------------------------------------------------------

#[inline(always)]
fn narrow_root(h: usize, j: usize) -> Complex {
    match h {
        2 => ROOT4[j],
        4 => ROOT8[j],
        8 => ROOT16[j],
        _ => unreachable!(),
    }
}

// Build half-size `H`'s twiddle vector in the exact lane order `split::<H>` produces.
// Because `store_complex` is the exact inverse of `load_complex`, mapping through `store_complex`
// -> `narrow_root` -> `load_complex` works automatically for every backend's native lane order.
#[inline(always)]
unsafe fn narrow_tw<V: Lanes, const H: usize>() -> (V, V) {
    if H == V::N {
        let mut tw = [Complex::ZERO; MAX_LANES];
        let mut j = 0;
        while j < H {
            tw[j] = narrow_root(H, j);
            j += 1;
        }
        return V::load_complex(tw.as_ptr());
    }
    let mut at = [Complex::ZERO; 2 * MAX_LANES];
    let mut i = 0;
    while i < 2 * V::N {
        at[i] = Complex::new(i as f64, 0.0);
        i += 1;
    }
    let (a, _) = V::load_complex(at.as_ptr());
    let (b, _) = V::load_complex(at.as_ptr().add(V::N));
    let (first, _) = V::split::<H>(a, b);
    let mut mapped = [Complex::ZERO; MAX_LANES];
    V::store_complex(mapped.as_mut_ptr(), first, V::splat(0.0));
    let mut lane = 0;
    while lane < V::N {
        let j = (mapped[lane].re as usize) % (2 * H);
        debug_assert!(j < H);
        mapped[lane] = narrow_root(H, j);
        lane += 1;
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
        (1, _) => unit2(x, y),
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

// Run every narrow layer from half-size `TOP` down to `1` across `n` points (`2 * V::N` points per
// iteration, held in 4 SIMD registers between a single load and store).
#[inline(always)]
unsafe fn narrow_run<V: Lanes, D: FftDir, const TOP: usize>(x: *mut Complex, n: usize) {
    debug_assert!(TOP <= V::N && n.is_multiple_of(2 * V::N));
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

// Scalar 4-point (radix-4 unit, zero multiplies) and 2-point passes.
#[inline(always)]
unsafe fn unit_pass_4_scalar<D: FftDir>(x: *mut Complex, m: usize) {
    let mut k = 0;
    while k < m {
        let (x0, x1, x2, x3) = (*x.add(k), *x.add(k + 1), *x.add(k + 2), *x.add(k + 3));
        let (y0, y1, y2, y3) = if !D::INV {
            let t0 = x0 + x2;
            let t2 = x0 - x2;
            let t1 = x1 + x3;
            let d = x1 - x3;
            let t3 = Complex::new(d.im, -d.re);
            (t0 + t1, t0 - t1, t2 + t3, t2 - t3)
        } else {
            let t0 = x0 + x1;
            let t1 = x0 - x1;
            let t2 = x2 + x3;
            let d = x2 - x3;
            let t3 = Complex::new(-d.im, d.re);
            (t0 + t2, t1 + t3, t0 - t2, t1 - t3)
        };
        *x.add(k) = y0;
        *x.add(k + 1) = y1;
        *x.add(k + 2) = y2;
        *x.add(k + 3) = y3;
        k += 4;
    }
}

#[inline(always)]
unsafe fn unit_pass_2_scalar(x: *mut Complex, m: usize) {
    let mut k = 0;
    while k < m {
        let (a, b) = (*x.add(k), *x.add(k + 1));
        *x.add(k) = a + b;
        *x.add(k + 1) = a - b;
        k += 2;
    }
}

// -----------------------------------------------------------------------------
// Power-of-two core: even-log2 leaf and depth-first cache-blocked traversal
// -----------------------------------------------------------------------------

// Leaf of size `m = 4^p` (`m >= 4`, and when `V::N > 1`, `m >= 2 * V::N` unless handled by scalar).
#[inline(always)]
unsafe fn leaf_even<V: Lanes, D: FftDir>(x: *mut Complex, m: usize, core_even: *const Complex) {
    debug_assert!(m.is_power_of_two() && m.trailing_zeros().is_multiple_of(2));
    if m < 4 {
        return;
    }
    if V::N == 1 {
        if !D::INV {
            let mut q = m / 4;
            while q >= 4 {
                double_layer::<f64, D>(x, m, q, core_even);
                q /= 4;
            }
            unit_pass_4_scalar::<D>(x, m);
        } else {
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
        return leaf_even::<f64, D>(x, m, core_even);
    }
    // `min_q`: smallest power of 4 >= V::N (4 for NEON/Wasm/AVX2; 16 for AVX-512).
    // Below `min_q`, the remaining block size is `min_q` (4 for NEON/Wasm/AVX2 -> top=2; 16 for
    // AVX-512 -> top=8), all run in one `narrow_run` pass.
    let min_q = if V::N <= 4 { 4 } else { 16 };
    let narrow_top = min_q / 2;
    if !D::INV {
        let mut q = m / 4;
        while q >= min_q {
            double_layer::<V, D>(x, m, q, core_even);
            q /= 4;
        }
        narrow_tail::<V, D>(x, m, narrow_top);
    } else {
        narrow_tail::<V, D>(x, m, narrow_top);
        let mut q = min_q;
        while q <= m / 4 {
            double_layer::<V, D>(x, m, q, core_even);
            q *= 4;
        }
    }
}

// Even-power-of-two block `n = 4^p`, depth-first past `leaf_log`.
#[inline(always)]
unsafe fn core_even_block<V: Lanes, D: FftDir>(x: *mut Complex, n: usize, core_even: *const Complex, k: Knobs) {
    debug_assert!(n.is_power_of_two() && n.trailing_zeros().is_multiple_of(2));
    let log = n.trailing_zeros();
    // Keep leaves at an even log >= 4 (`16 = 2 * MAX_LANES`) so every backend runs wide passes above.
    let leaf_log = (k.leaf_log & !1).max(4);
    if log <= leaf_log {
        return leaf_even::<V, D>(x, n, core_even);
    }
    let leaf_len = 1usize << leaf_log;
    let levels = (log - leaf_log) / 2;
    let mut at = 0;
    while at < n {
        if !D::INV {
            let mut level = 0;
            while level < levels {
                let len = n >> (2 * level);
                if at & (len - 1) == 0 {
                    pass_4::<V, D>(x.add(at), len / 4, core_even);
                }
                level += 1;
            }
        }
        leaf_even::<V, D>(x.add(at), leaf_len, core_even);
        at += leaf_len;
        if D::INV {
            let mut level = levels;
            while level > 0 {
                level -= 1;
                let len = n >> (2 * level);
                if at & (len - 1) == 0 {
                    pass_4::<V, D>(x.add(at - len), len / 4, core_even);
                }
            }
        }
    }
}

// Arbitrary power-of-two block `n = 2^k` (`n >= 2`).
#[inline(always)]
unsafe fn core_block<V: Lanes, D: FftDir>(
    x: *mut Complex,
    n: usize,
    top_rad2: *const Complex,
    core_even: *const Complex,
    k: Knobs,
) {
    debug_assert!(n.is_power_of_two());
    if n < 2 {
        return;
    }
    if n == 2 {
        return unit_pass_2_scalar(x, 2);
    }
    let odd_log = !n.trailing_zeros().is_multiple_of(2);
    if !odd_log {
        return core_even_block::<V, D>(x, n, core_even, k);
    }
    let half = n / 2;
    if V::N > 1 && n < 2 * V::N {
        return core_block::<f64, D>(x, n, top_rad2, core_even, k);
    }
    if !D::INV {
        single_layer::<V, D>(x, n, half, top_rad2);
        if half >= 2 * V::N || V::N == 1 {
            core_even_block::<V, D>(x, half, core_even, k);
            core_even_block::<V, D>(x.add(half), half, core_even, k);
        } else {
            // Only `half == V::N` (e.g. `n == 8` on AVX2 -> `half == 4`): both halves together are `2 * V::N`.
            narrow_tail::<V, D>(x, n, half / 2);
        }
    } else {
        if half >= 2 * V::N || V::N == 1 {
            core_even_block::<V, D>(x, half, core_even, k);
            core_even_block::<V, D>(x.add(half), half, core_even, k);
        } else {
            narrow_tail::<V, D>(x, n, half / 2);
        }
        single_layer::<V, D>(x, n, half, top_rad2);
    }
}

#[inline(always)]
unsafe fn core_2_on<V: Lanes, D: FftDir>(buf: &mut [Complex], top_rad2: &[Complex], core_even: &[Complex], k: Knobs) {
    core_block::<V, D>(buf.as_mut_ptr(), buf.len(), top_rad2.as_ptr(), core_even.as_ptr(), k);
}

by_arch!(fn core_2<D: FftDir>(buf: &mut [Complex], top_rad2: &[Complex], core_even: &[Complex], k: Knobs) => core_2_on);

// -----------------------------------------------------------------------------
// Outer odd-radix stages: radix-3, radix-5, radix-7
// -----------------------------------------------------------------------------

#[inline(always)]
unsafe fn pass_3<V: Lanes, D: FftDir>(buf: *mut Complex, leg: usize, tw: *const Complex, (from, to): (usize, usize)) {
    debug_assert!((to - from).is_multiple_of(V::N));
    let half = V::splat(0.5);
    let s1 = V::splat(if D::INV { R3_S1 } else { -R3_S1 });
    let (p0, p1, p2) = (buf, buf.add(leg), buf.add(2 * leg));
    let (w1_ptr, w2_ptr) = (tw, tw.add(leg));
    let mut j = from;
    while j < to {
        let mut x0 = V::load_complex(p0.add(j));
        let mut x1 = V::load_complex(p1.add(j));
        let mut x2 = V::load_complex(p2.add(j));
        let w1 = V::load_complex(w1_ptr.add(j));
        let w2 = V::load_complex(w2_ptr.add(j));
        if D::INV {
            x1 = cmul_conj(x1, w1);
            x2 = cmul_conj(x2, w2);
        }
        let t1 = cadd(x1, x2);
        let t2 = csub(x1, x2);
        let y0 = cadd(x0, t1);
        let m1 = (half.fnmadd(t1.0, x0.0), half.fnmadd(t1.1, x0.1));
        // i * s1 * t2 = (-s1 * t2.im, s1 * t2.re)
        let m2 = (s1.vmul(t2.1).vneg(), s1.vmul(t2.0));
        let mut y1 = cadd(m1, m2);
        let mut y2 = csub(m1, m2);
        if !D::INV {
            y1 = cmul(y1, w1);
            y2 = cmul(y2, w2);
        }
        x0 = y0;
        V::store_complex(p0.add(j), x0.0, x0.1);
        V::store_complex(p1.add(j), y1.0, y1.1);
        V::store_complex(p2.add(j), y2.0, y2.1);
        j += V::N;
    }
}

#[inline(always)]
unsafe fn pass_5<V: Lanes, D: FftDir>(
    buf: *mut Complex,
    leg: usize,
    tw: *const Complex,
    (from, to): (usize, usize),
    knobs: Knobs,
) {
    debug_assert!((to - from).is_multiple_of(V::N));
    let quarter = V::splat(0.25);
    let c2 = V::splat(R5_C2);
    let s1 = V::splat(if D::INV { R5_S1 } else { -R5_S1 });
    let s2 = V::splat(if D::INV { R5_S2 } else { -R5_S2 });
    let far = super::reaches(knobs.prefetch_from, leg);
    let mut j = from;
    while j < to {
        if far {
            let ah = j + knobs.prefetch_ahead;
            for i in 0..5 {
                V::prefetch(buf.wrapping_add(i * leg + ah));
                if i < 4 {
                    V::prefetch(tw.wrapping_add(i * leg + ah));
                }
            }
        }
        let x0 = V::load_complex(buf.add(j));
        let mut x1 = V::load_complex(buf.add(leg + j));
        let mut x2 = V::load_complex(buf.add(2 * leg + j));
        let mut x3 = V::load_complex(buf.add(3 * leg + j));
        let mut x4 = V::load_complex(buf.add(4 * leg + j));
        let w1 = V::load_complex(tw.add(j));
        let w2 = V::load_complex(tw.add(leg + j));
        let w3 = V::load_complex(tw.add(2 * leg + j));
        let w4 = V::load_complex(tw.add(3 * leg + j));
        if D::INV {
            x1 = cmul_conj(x1, w1);
            x2 = cmul_conj(x2, w2);
            x3 = cmul_conj(x3, w3);
            x4 = cmul_conj(x4, w4);
        }
        let t1 = cadd(x1, x4);
        let t2 = cadd(x2, x3);
        let t3 = csub(x1, x4);
        let t4 = csub(x2, x3);
        let t5 = cadd(t1, t2);
        let y0 = cadd(x0, t5);
        let m1 = (quarter.fnmadd(t5.0, x0.0), quarter.fnmadd(t5.1, x0.1));
        let td = csub(t1, t2);
        let m2 = (c2.vmul(td.0), c2.vmul(td.1));
        let a1 = cadd(m1, m2);
        let a2 = csub(m1, m2);
        // b1 = s1 * t3 + s2 * t4, b2 = s2 * t3 - s1 * t4
        let b1 = (s2.fmadd(t4.0, s1.vmul(t3.0)), s2.fmadd(t4.1, s1.vmul(t3.1)));
        let b2 = (s1.fnmadd(t4.0, s2.vmul(t3.0)), s1.fnmadd(t4.1, s2.vmul(t3.1)));
        let ib1 = cmul_pos_i(b1);
        let ib2 = cmul_pos_i(b2);
        let mut y1 = cadd(a1, ib1);
        let mut y4 = csub(a1, ib1);
        let mut y2 = cadd(a2, ib2);
        let mut y3 = csub(a2, ib2);
        if !D::INV {
            y1 = cmul(y1, w1);
            y2 = cmul(y2, w2);
            y3 = cmul(y3, w3);
            y4 = cmul(y4, w4);
        }
        V::store_complex(buf.add(j), y0.0, y0.1);
        V::store_complex(buf.add(leg + j), y1.0, y1.1);
        V::store_complex(buf.add(2 * leg + j), y2.0, y2.1);
        V::store_complex(buf.add(3 * leg + j), y3.0, y3.1);
        V::store_complex(buf.add(4 * leg + j), y4.0, y4.1);
        j += V::N;
    }
}

#[inline(always)]
unsafe fn pass_7<V: Lanes, D: FftDir>(
    buf: *mut Complex,
    leg: usize,
    tw: *const Complex,
    (from, to): (usize, usize),
    knobs: Knobs,
) {
    debug_assert!((to - from).is_multiple_of(V::N));
    let (c1, c2, c3) = (V::splat(R7_C1), V::splat(R7_C2), V::splat(R7_C3));
    let (s1, s2, s3) = if D::INV {
        (V::splat(R7_S1), V::splat(R7_S2), V::splat(R7_S3))
    } else {
        (V::splat(-R7_S1), V::splat(-R7_S2), V::splat(-R7_S3))
    };
    let far = super::reaches(knobs.prefetch_from, leg);
    let mut j = from;
    while j < to {
        if far {
            let ah = j + knobs.prefetch_ahead;
            for i in 0..7 {
                V::prefetch(buf.wrapping_add(i * leg + ah));
                if i < 6 {
                    V::prefetch(tw.wrapping_add(i * leg + ah));
                }
            }
        }
        let x0 = V::load_complex(buf.add(j));
        let mut x1 = V::load_complex(buf.add(leg + j));
        let mut x2 = V::load_complex(buf.add(2 * leg + j));
        let mut x3 = V::load_complex(buf.add(3 * leg + j));
        let mut x4 = V::load_complex(buf.add(4 * leg + j));
        let mut x5 = V::load_complex(buf.add(5 * leg + j));
        let mut x6 = V::load_complex(buf.add(6 * leg + j));
        let w1 = V::load_complex(tw.add(j));
        let w2 = V::load_complex(tw.add(leg + j));
        let w3 = V::load_complex(tw.add(2 * leg + j));
        let w4 = V::load_complex(tw.add(3 * leg + j));
        let w5 = V::load_complex(tw.add(4 * leg + j));
        let w6 = V::load_complex(tw.add(5 * leg + j));
        if D::INV {
            x1 = cmul_conj(x1, w1);
            x2 = cmul_conj(x2, w2);
            x3 = cmul_conj(x3, w3);
            x4 = cmul_conj(x4, w4);
            x5 = cmul_conj(x5, w5);
            x6 = cmul_conj(x6, w6);
        }
        let u1 = cadd(x1, x6);
        let u2 = cadd(x2, x5);
        let u3 = cadd(x3, x4);
        let v1 = csub(x1, x6);
        let v2 = csub(x2, x5);
        let v3 = csub(x3, x4);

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

        let iq1 = cmul_pos_i(q1);
        let iq2 = cmul_pos_i(q2);
        let iq3 = cmul_pos_i(q3);

        let mut y1 = cadd(r1, iq1);
        let mut y6 = csub(r1, iq1);
        let mut y2 = cadd(r2, iq2);
        let mut y5 = csub(r2, iq2);
        let mut y3 = cadd(r3, iq3);
        let mut y4 = csub(r3, iq3);
        if !D::INV {
            y1 = cmul(y1, w1);
            y2 = cmul(y2, w2);
            y3 = cmul(y3, w3);
            y4 = cmul(y4, w4);
            y5 = cmul(y5, w5);
            y6 = cmul(y6, w6);
        }
        V::store_complex(buf.add(j), y0.0, y0.1);
        V::store_complex(buf.add(leg + j), y1.0, y1.1);
        V::store_complex(buf.add(2 * leg + j), y2.0, y2.1);
        V::store_complex(buf.add(3 * leg + j), y3.0, y3.1);
        V::store_complex(buf.add(4 * leg + j), y4.0, y4.1);
        V::store_complex(buf.add(5 * leg + j), y5.0, y5.1);
        V::store_complex(buf.add(6 * leg + j), y6.0, y6.1);
        j += V::N;
    }
}

#[inline(always)]
unsafe fn stage_on<V: Lanes, D: FftDir>(buf: *mut Complex, n: usize, radix: usize, tw: *const Complex, k: Knobs) {
    let leg = match radix {
        3 => n / 3,
        5 => n / 5,
        7 => n / 7,
        _ => unreachable!(),
    };
    let whole = leg - leg % V::N;
    match radix {
        3 => {
            if whole > 0 {
                pass_3::<V, D>(buf, leg, tw, (0, whole));
            }
            if whole < leg {
                pass_3::<f64, D>(buf, leg, tw, (whole, leg));
            }
        }
        5 => {
            if whole > 0 {
                pass_5::<V, D>(buf, leg, tw, (0, whole), k);
            }
            if whole < leg {
                pass_5::<f64, D>(buf, leg, tw, (whole, leg), k);
            }
        }
        7 => {
            if whole > 0 {
                pass_7::<V, D>(buf, leg, tw, (0, whole), k);
            }
            if whole < leg {
                pass_7::<f64, D>(buf, leg, tw, (whole, leg), k);
            }
        }
        _ => unreachable!(),
    }
}

// Run all power-of-two cores under the outer stages. Small cores (`< 2 * V::N`) run across all
// blocks at once in `narrow_tail`.
#[inline(always)]
unsafe fn cores_on<V: Lanes, D: FftDir>(
    x: *mut Complex,
    n: usize,
    core: usize,
    top_rad2: *const Complex,
    core_even: *const Complex,
    k: Knobs,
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
            core_block::<f64, D>(x.add(at), core, top_rad2, core_even, k);
            at += core;
        }
        return;
    }
    let mut at = 0;
    while at < n {
        core_block::<V, D>(x.add(at), core, top_rad2, core_even, k);
        at += core;
    }
}

// Full mixed-radix transform on one thread.
#[inline(always)]
unsafe fn fft_on<V: Lanes, D: FftDir>(buf: &mut [Complex], tables: &StageTables<'_>, k: Knobs) {
    let (x, n) = (buf.as_mut_ptr(), buf.len());
    let mut lens = [n; MAX_STAGES + 1];
    let mut i = 0;
    while i < MAX_STAGES {
        let radix = tables.outer[i].0;
        lens[i + 1] = match lens[i].checked_div(radix) {
            Some(len) => len,
            None => lens[i],
        };
        i += 1;
    }
    let core = lens[MAX_STAGES];
    let (top_rad2, core_even) = (tables.top_rad2.as_ptr(), tables.core_even.as_ptr());
    debug_assert!(core.is_power_of_two());

    if D::INV {
        cores_on::<V, D>(x, n, core, top_rad2, core_even, k);
    }
    let mut step = 0;
    while step < MAX_STAGES {
        let at = if D::INV { MAX_STAGES - 1 - step } else { step };
        let (radix, tw) = tables.outer[at];
        if radix != 0 {
            let mut block = 0;
            while block < n {
                stage_on::<V, D>(x.add(block), lens[at], radix, tw.as_ptr(), k);
                block += lens[at];
            }
        }
        step += 1;
    }
    if !D::INV {
        cores_on::<V, D>(x, n, core, top_rad2, core_even, k);
    }
}

by_arch!(fn fft_serial<D: FftDir>(buf: &mut [Complex], tables: &StageTables<'_>, k: Knobs) => fft_on);
