//! Twiddle tables: each outer stage's root powers and the power-of-two core's radix-4/radix-2
//! tables, plus the bit-reversed recombine roots for `Product`. Backward is forward's conjugate
//! transpose on the same roots, so there is no inverse table.

use super::simd::{as_complex_mut, by_arch, cmul, unit_root, Complex, Lanes};
use super::size::{complex_table_len, product_table_words, recombine_tw_len};
#[cfg(feature = "std")]
use super::size::{size_parts, FFT_ODD_PARTS};
use super::transform::{fft_radix, turned_bits};
#[cfg(feature = "std")]
use std::sync::{Arc, RwLock};

/// Transform direction marker: [`FftForward`] or [`FftBackward`].
pub trait FftDir {
    const INV: bool;
}

/// Forward DIF transform (`X[k] = sum x[j] e^(-2 pi i j k / n)`).
pub struct FftForward;
impl FftDir for FftForward {
    const INV: bool = false;
}

/// Backward DIT transform (exact conjugate transpose of forward; unscaled sum with `e^(+2 pi i j k / n)`).
pub struct FftBackward;
impl FftDir for FftBackward {
    const INV: bool = true;
}

/// Tables for a complex transform: the process's cache ([`dyn_fft_table`]) or ones built in lent
/// memory ([`SliceFftTwiddles`]). Sealed.
pub trait FftTwiddles: Tables {}

pub trait Tables: Send + Sync {
    /// Outer stage `(radix, len)` twiddles: `(radix - 1)` contiguous legs of `len / radix` points.
    fn stage(&self, radix: usize, len: usize) -> &[Complex];
    /// Top radix-2 layer when the power-of-two core has an odd `log2` (`core / 2` points); empty
    /// when `log2(core)` is even.
    fn top_rad2(&self) -> &[Complex];
    /// Even-power radix-4 core table: layer with quarter size `q` (`q = 1, 4, 16, ...`) starts at
    /// `q - 1` with `3 * q` entries (`w1`, `w2`, `w3` of length `q` each).
    fn core_even(&self) -> &[Complex];
}

// Maximum outer odd-radix stages: `9 = 3 * 3` has two.
pub(crate) const MAX_STAGES: usize = 2;

// Extract outer odd stages (outermost first) and power-of-two core length.
pub(crate) fn stages(mut n: usize) -> ([(usize, usize); MAX_STAGES], usize) {
    let mut outer = [(0, 0); MAX_STAGES];
    let mut cnt = 0;
    while n > 1 && fft_radix(n) != 2 {
        let radix = fft_radix(n);
        outer[cnt] = (radix, n);
        cnt += 1;
        n /= radix;
    }
    debug_assert!(n.is_power_of_two(), "a transform size is 1, 3, 5, 7 or 9 times a power of two");
    (outer, n)
}

#[inline(always)]
pub(crate) fn stage_tw_len(radix: usize, len: usize) -> usize {
    (radix - 1) * (len / radix)
}

// -----------------------------------------------------------------------------
// Fast SIMD block-anchored root generation (<= 1.5 ULP error, zero drift)
// -----------------------------------------------------------------------------

const ANCHOR_BLOCK: usize = 64;

#[inline(always)]
unsafe fn scale_complex_on<V: Lanes>(src: &[Complex], dst: &mut [Complex], anchor: Complex) {
    debug_assert!(src.len() == dst.len());
    let len = src.len();
    let whole = len - len % V::N;
    let (ar, ai) = (V::splat(anchor.re), V::splat(anchor.im));
    let (sp, dp) = (src.as_ptr(), dst.as_mut_ptr());
    let mut i = 0;
    while i < whole {
        let (xr, xi) = V::load_complex(sp.add(i));
        let (yr, yi) = cmul((xr, xi), (ar, ai));
        V::store_complex(dp.add(i), yr, yi);
        i += V::N;
    }
    while i < len {
        *dp.add(i) = *sp.add(i) * anchor;
        i += 1;
    }
}

by_arch!(fn scale_complex<>(src: &[Complex], dst: &mut [Complex], anchor: Complex) => scale_complex_on);

// Fill `dst[j] = unit_root(stride * j, n)` for `j in 0..dst.len()`.
// Anchored every 64 entries by exact `unit_root`, stepped by SIMD `cmul`: <= 1.5 ULP everywhere.
fn fill_powers(stride: usize, n: usize, dst: &mut [Complex]) {
    let len = dst.len();
    if len == 0 {
        return;
    }
    let head = len.min(ANCHOR_BLOCK);
    for (j, slot) in dst[..head].iter_mut().enumerate() {
        *slot = unit_root(stride * j, n);
    }
    if len <= ANCHOR_BLOCK {
        return;
    }
    let (base_block, rest) = dst.split_at_mut(ANCHOR_BLOCK);
    let mut base = ANCHOR_BLOCK;
    for chunk in rest.chunks_mut(ANCHOR_BLOCK) {
        let anchor = unit_root(stride * base, n);
        scale_complex(&base_block[..chunk.len()], chunk, anchor);
        base += chunk.len();
    }
}

// Fill outer stage `(radix, len)`: legs `1..radix`, each of length `m = len / radix`.
fn fill_stage(radix: usize, len: usize, dst: &mut [Complex]) {
    let m = len / radix;
    debug_assert!(dst.len() == (radix - 1) * m);
    for (leg_idx, leg) in dst.chunks_exact_mut(m).enumerate() {
        fill_powers(leg_idx + 1, len, leg);
    }
}

// Fill radix-4 core layers from `have_size` (a power of 4, e.g. 1) up to `target_size` (a power of
// 4). `dst` has length `target_size - 1`.
fn fill_core_even(have_size: usize, target_size: usize, dst: &mut [Complex]) {
    debug_assert!(have_size.is_power_of_two() && target_size.is_power_of_two());
    debug_assert!(have_size.trailing_zeros().is_multiple_of(2) && target_size.trailing_zeros().is_multiple_of(2));
    debug_assert!(dst.len() == target_size - 1);
    let mut q = have_size;
    while 4 * q <= target_size {
        let n = 4 * q;
        let layer = &mut dst[q - 1..4 * q - 1];
        let (w1, rest) = layer.split_at_mut(q);
        let (w2, w3) = rest.split_at_mut(q);
        fill_powers(1, n, w1);
        fill_powers(2, n, w2);
        fill_powers(3, n, w3);
        q *= 4;
    }
}

// Fill bit-reversed core roots for `Product`'s stages'-order real-FFT recombination on packed
// complex length `m = o * 2^t` (`t >= 1`).
// - For `o == 1` (`m == core`): `dst` has length `core / 2`. Sub-block `j` (`h = 2^(j-1)`) sits at
//   `dst[h..2*h]` holding `unit_root(rev_t(2*h + r), core)` for `r in 0..h`.
// - For `o > 1`: `dst` has length `core`, holding `unit_root(rev_t(q), core)` for `q in 0..core`.
pub(crate) fn fill_recombine_tw(m: usize, dst: &mut [Complex]) {
    debug_assert!(m >= 2 && m.is_multiple_of(2));
    let bits = m.trailing_zeros();
    let core = 1usize << bits;
    let pure_pow2 = m == core;
    debug_assert!(dst.len() == recombine_tw_len(m));

    if !pure_pow2 {
        let head = core.min(ANCHOR_BLOCK);
        for (q, slot) in dst[..head].iter_mut().enumerate() {
            *slot = unit_root(turned_bits(q, bits), core);
        }
        if core > ANCHOR_BLOCK {
            let (base_block, rest) = dst.split_at_mut(ANCHOR_BLOCK);
            let mut base = ANCHOR_BLOCK;
            for chunk in rest.chunks_mut(ANCHOR_BLOCK) {
                let anchor = unit_root(turned_bits(base, bits), core);
                scale_complex(&base_block[..chunk.len()], chunk, anchor);
                base += chunk.len();
            }
        }
        return;
    }

    dst[0] = Complex::ONE;
    let mut base_r = [Complex::ZERO; ANCHOR_BLOCK];
    let have_base = core.min(ANCHOR_BLOCK);
    for (r, slot) in base_r[..have_base].iter_mut().enumerate() {
        *slot = unit_root(turned_bits(r, bits), core);
    }
    let mut h = 1;
    while h < core / 2 {
        let sub = &mut dst[h..2 * h];
        if h <= ANCHOR_BLOCK {
            for (r, slot) in sub.iter_mut().enumerate() {
                *slot = unit_root(turned_bits(2 * h + r, bits), core);
            }
        } else {
            let mut base = 0;
            for chunk in sub.chunks_mut(ANCHOR_BLOCK) {
                let anchor = unit_root(turned_bits(2 * h + base, bits), core);
                scale_complex(&base_r[..chunk.len()], chunk, anchor);
                base += chunk.len();
            }
        }
        h *= 2;
    }
}

// -----------------------------------------------------------------------------
// Lent twiddle tables (zero allocation, `no_std` and `std` `*_in` constructors)
// -----------------------------------------------------------------------------

/// Twiddle tables for one complex transform built in caller-lent memory (`n - 1` `Complex` values).
#[derive(Clone, Copy)]
pub struct SliceFftTwiddles<'t> {
    tw: &'t [Complex],
    outer: [(usize, usize, usize); MAX_STAGES],
    top_rad2: (usize, usize),
    core_even: (usize, usize),
}

impl core::fmt::Debug for SliceFftTwiddles<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "SliceFftTwiddles {{ {} points }}", self.tw.len())
    }
}

impl<'t> SliceFftTwiddles<'t> {
    /// Build twiddle tables for a transform of `n` points inside `buf` (at least `n.saturating_sub(1)`
    /// `Complex` entries; need not be zeroed).
    pub fn build(n: usize, buf: &'t mut [Complex]) -> Self {
        let need = complex_table_len(n);
        assert!(buf.len() >= need, "a transform of {n} points takes {need} table points and was lent {}", buf.len());
        let buf = &mut buf[..need];
        if n <= 1 {
            return SliceFftTwiddles { tw: buf, outer: [(0, 0, 0); MAX_STAGES], top_rad2: (0, 0), core_even: (0, 0) };
        }
        let (stage_list, core) = stages(n);
        let mut outer = [(0, 0, 0); MAX_STAGES];
        let mut at = 0;
        for (slot, (radix, len)) in outer.iter_mut().zip(stage_list) {
            if radix != 0 {
                let sz = stage_tw_len(radix, len);
                fill_stage(radix, len, &mut buf[at..at + sz]);
                *slot = (radix, len, at);
                at += sz;
            }
        }
        let odd_log = !core.trailing_zeros().is_multiple_of(2);
        let top_rad2 = if odd_log {
            let h = core / 2;
            fill_powers(1, core, &mut buf[at..at + h]);
            let span = (at, h);
            at += h;
            span
        } else {
            (at, 0)
        };
        let even_size = if odd_log { core / 2 } else { core };
        let even_len = even_size - 1;
        debug_assert!(at + even_len == need);
        if even_len > 0 {
            fill_core_even(1, even_size, &mut buf[at..at + even_len]);
        }
        SliceFftTwiddles { tw: buf, outer, top_rad2, core_even: (at, even_len) }
    }
}

impl FftTwiddles for SliceFftTwiddles<'_> {}

impl Tables for SliceFftTwiddles<'_> {
    fn stage(&self, radix: usize, len: usize) -> &[Complex] {
        for (r, l, at) in self.outer {
            if (r, l) == (radix, len) {
                return &self.tw[at..at + stage_tw_len(r, l)];
            }
        }
        unreachable!("the table has no radix-{radix} stage of {len} points")
    }

    fn top_rad2(&self) -> &[Complex] {
        let (at, len) = self.top_rad2;
        &self.tw[at..at + len]
    }

    fn core_even(&self) -> &[Complex] {
        let (at, len) = self.core_even;
        &self.tw[at..at + len]
    }
}

// Lent tables for `Product`: complex tables for `m = digits / 2` plus bit-reversed recombine roots.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ProductLent<'t> {
    pub(crate) complex: SliceFftTwiddles<'t>,
    pub(crate) recombine: &'t [Complex],
}

impl<'t> ProductLent<'t> {
    pub(crate) fn build(digits: usize, words: &'t mut [u64]) -> Self {
        let need_words = product_table_words(digits).expect("checked at plan time");
        assert!(words.len() >= need_words, "a product's tables take {need_words} words and were lent {}", words.len());
        let m = digits / 2;
        let c_len = complex_table_len(m);
        let r_len = recombine_tw_len(m);
        let all = as_complex_mut(&mut words[..need_words]);
        let (c_buf, r_buf) = all.split_at_mut(c_len);
        let complex = SliceFftTwiddles::build(m, c_buf);
        fill_recombine_tw(m, &mut r_buf[..r_len]);
        ProductLent { complex, recombine: &r_buf[..r_len] }
    }
}

// -----------------------------------------------------------------------------
// Process-global cached twiddle tables (`std` feature only)
// -----------------------------------------------------------------------------

#[cfg(all(test, feature = "std"))]
thread_local! {
    pub(crate) static CACHE_FETCHES: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
}

#[cfg(feature = "std")]
const MAX_TWOS: usize = 32;

#[cfg(feature = "std")]
struct DynFftTables {
    // Growing even-power radix-4 core table: length `4^p - 1`.
    core_even: Option<Arc<Vec<Complex>>>,
    // Odd-log2 top radix-2 layers indexed by `k = 1, 3, 5, ...` -> slot `k / 2`.
    top_rad2: [Option<Arc<Vec<Complex>>>; MAX_TWOS / 2],
    // Outer stage tables indexed by `(odd_part - 1, twos)`.
    stages: [[Option<Arc<Vec<Complex>>>; MAX_TWOS]; FFT_ODD_PARTS.len() - 1],
    // Bit-reversed recombine tables for `Product`: pure power of 2 (`[0][twos]`) and mixed (`[1][twos]`).
    recombine: [[Option<Arc<Vec<Complex>>>; MAX_TWOS]; 2],
}

#[cfg(feature = "std")]
fn stage_slot(len: usize) -> (usize, usize) {
    match size_parts(len) {
        Some((part, twos)) if part > 0 && twos < MAX_TWOS => (part - 1, twos),
        _ => unreachable!("no stage has {len} points"),
    }
}

#[cfg(feature = "std")]
impl DynFftTables {
    const fn new() -> Self {
        DynFftTables {
            core_even: None,
            top_rad2: [const { None }; MAX_TWOS / 2],
            stages: [const { [const { None }; MAX_TWOS] }; FFT_ODD_PARTS.len() - 1],
            recombine: [const { [const { None }; MAX_TWOS] }; 2],
        }
    }

    fn handles(&self, outer: [(usize, usize); MAX_STAGES], core: usize) -> Option<DynFftTwiddles> {
        let odd_log = core > 1 && !core.trailing_zeros().is_multiple_of(2);
        let even_size = if odd_log { core / 2 } else { core };
        let core_even = if even_size > 1 {
            let tbl = self.core_even.as_ref().filter(|t| t.len() >= even_size - 1)?;
            Some(Arc::clone(tbl))
        } else {
            None
        };
        let top_rad2 = if odd_log {
            let slot = (core.trailing_zeros() as usize) / 2;
            Some(Arc::clone(self.top_rad2[slot].as_ref()?))
        } else {
            None
        };
        let mut found = [const { None }; MAX_STAGES];
        for (slot, (radix, len)) in found.iter_mut().zip(outer) {
            if radix != 0 {
                let (kind, twos) = stage_slot(len);
                *slot = Some(((radix, len), Arc::clone(self.stages[kind][twos].as_ref()?)));
            }
        }
        Some(DynFftTwiddles { core_even, top_rad2, outer: found })
    }

    fn ensure_core_even(&mut self, target_size: usize) {
        if target_size <= 1 {
            return;
        }
        let have_size = self.core_even.as_ref().map_or(1, |t| t.len() + 1);
        if target_size <= have_size {
            return;
        }
        let mut grown = vec![Complex::ZERO; target_size - 1];
        if let Some(old) = &self.core_even {
            grown[..old.len()].copy_from_slice(old);
        }
        fill_core_even(have_size, target_size, &mut grown);
        self.core_even = Some(Arc::new(grown));
    }

    fn ensure_top_rad2(&mut self, core: usize) {
        let slot = (core.trailing_zeros() as usize) / 2;
        if self.top_rad2[slot].is_none() {
            let mut tbl = vec![Complex::ZERO; core / 2];
            fill_powers(1, core, &mut tbl);
            self.top_rad2[slot] = Some(Arc::new(tbl));
        }
    }

    fn ensure_stage(&mut self, radix: usize, len: usize) {
        let (kind, twos) = stage_slot(len);
        if self.stages[kind][twos].is_none() {
            let mut tbl = vec![Complex::ZERO; stage_tw_len(radix, len)];
            fill_stage(radix, len, &mut tbl);
            self.stages[kind][twos] = Some(Arc::new(tbl));
        }
    }

    fn recombine_handle(&self, m: usize) -> Option<Arc<Vec<Complex>>> {
        let twos = m.trailing_zeros() as usize;
        let kind = usize::from(m != (1usize << twos));
        self.recombine[kind][twos].as_ref().map(Arc::clone)
    }

    fn ensure_recombine(&mut self, m: usize) {
        let twos = m.trailing_zeros() as usize;
        let kind = usize::from(m != (1usize << twos));
        if self.recombine[kind][twos].is_none() {
            let mut tbl = vec![Complex::ZERO; recombine_tw_len(m)];
            fill_recombine_tw(m, &mut tbl);
            self.recombine[kind][twos] = Some(Arc::new(tbl));
        }
    }
}

#[cfg(feature = "std")]
type OuterTable = Option<((usize, usize), Arc<Vec<Complex>>)>;

/// Cached twiddle table handles from the process-global cache (`std` feature).
#[cfg(feature = "std")]
#[derive(Clone)]
pub struct DynFftTwiddles {
    core_even: Option<Arc<Vec<Complex>>>,
    top_rad2: Option<Arc<Vec<Complex>>>,
    outer: [OuterTable; MAX_STAGES],
}

#[cfg(feature = "std")]
impl FftTwiddles for DynFftTwiddles {}

#[cfg(feature = "std")]
impl Tables for DynFftTwiddles {
    fn stage(&self, radix: usize, len: usize) -> &[Complex] {
        for (key, tw) in self.outer.iter().flatten() {
            if *key == (radix, len) {
                return tw;
            }
        }
        unreachable!("the table has no radix-{radix} stage of {len} points")
    }

    fn top_rad2(&self) -> &[Complex] {
        self.top_rad2.as_deref().map_or(&[], Vec::as_slice)
    }

    fn core_even(&self) -> &[Complex] {
        self.core_even.as_deref().map_or(&[], Vec::as_slice)
    }
}

#[cfg(feature = "std")]
static DYN_FFT_CACHE: RwLock<DynFftTables> = RwLock::new(DynFftTables::new());

/// Fetch or build twiddle tables for a complex transform of `n` points from the process cache.
#[cfg(feature = "std")]
pub fn dyn_fft_table(n: usize) -> DynFftTwiddles {
    #[cfg(all(test, feature = "std"))]
    CACHE_FETCHES.with(|f| f.set(f.get() + 1));
    if n <= 1 {
        return DynFftTwiddles { core_even: None, top_rad2: None, outer: [const { None }; MAX_STAGES] };
    }
    let (outer, core) = stages(n);
    if let Some(tw) = DYN_FFT_CACHE.read().unwrap_or_else(|e| e.into_inner()).handles(outer, core) {
        return tw;
    }
    let mut cache = DYN_FFT_CACHE.write().unwrap_or_else(|e| e.into_inner());
    let odd_log = !core.trailing_zeros().is_multiple_of(2);
    let even_size = if odd_log { core / 2 } else { core };
    cache.ensure_core_even(even_size);
    if odd_log {
        cache.ensure_top_rad2(core);
    }
    for (radix, len) in outer {
        if radix != 0 {
            cache.ensure_stage(radix, len);
        }
    }
    cache.handles(outer, core).unwrap()
}

// Fetch or build both complex transform tables and bit-reversed recombine roots for `Product`
// (packed complex length `m = digits / 2`).
#[cfg(feature = "std")]
pub(crate) fn dyn_product_tables(m: usize) -> (DynFftTwiddles, Arc<Vec<Complex>>) {
    #[cfg(all(test, feature = "std"))]
    CACHE_FETCHES.with(|f| f.set(f.get() + 1));
    let (outer, core) = stages(m);
    {
        let cache = DYN_FFT_CACHE.read().unwrap_or_else(|e| e.into_inner());
        if let (Some(tw), Some(rec)) = (cache.handles(outer, core), cache.recombine_handle(m)) {
            return (tw, rec);
        }
    }
    let mut cache = DYN_FFT_CACHE.write().unwrap_or_else(|e| e.into_inner());
    let odd_log = !core.trailing_zeros().is_multiple_of(2);
    let even_size = if odd_log { core / 2 } else { core };
    cache.ensure_core_even(even_size);
    if odd_log {
        cache.ensure_top_rad2(core);
    }
    for (radix, len) in outer {
        if radix != 0 {
            cache.ensure_stage(radix, len);
        }
    }
    cache.ensure_recombine(m);
    (cache.handles(outer, core).unwrap(), cache.recombine_handle(m).unwrap())
}

// Run `$body` with `$tw` bound to lent tables if present, else the process's cached tables (`std`).
macro_rules! with_tables {
    ($lent:expr, $n:expr, |$tw:ident| $body:expr) => {
        match $lent {
            Some(lent) => {
                let $tw = &lent;
                $body
            }
            #[cfg(feature = "std")]
            None => {
                let $tw = &$crate::twiddles::dyn_fft_table($n);
                $body
            }
            #[cfg(not(feature = "std"))]
            None => unreachable!("a plan without lent tables in a build without `std`"),
        }
    };
}
pub(crate) use with_tables;
