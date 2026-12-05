//! Twiddle tables: each outer stage's root powers and the power-of-two core's radix-4/radix-2
//! tables, plus the bit-reversed recombine roots for `Product`. Backward is forward's conjugate
//! transpose on the same roots, so there is no inverse table.

use super::simd::{as_complex_mut, by_arch, cmul, csqr, unit_root, Complex, Lanes};
use super::size::{product_table_words, recombine_tw_len, FFT_ODD_PARTS};
#[cfg(feature = "std")]
use super::size::size_parts;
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
    /// Even-power radix-4 core table: layer with quarter size `q` (`q = 4, 16, 64, ...`) starts at
    /// `q - 4` with `3 * q` entries (`w1`, `w2`, `w3` of length `q` each).
    fn core_even(&self) -> &[Complex];
}

// Maximum outer odd-radix stages over `FFT_ODD_PARTS` (3: `27` and `45`). Every odd part must
// factor over the stage radices 3, 5 and 7.
pub(crate) const MAX_STAGES: usize = {
    let (mut most, mut part) = (0, 0);
    while part < FFT_ODD_PARTS.len() {
        let (mut odd, mut count) = (FFT_ODD_PARTS[part], 0);
        while odd > 1 {
            assert!(fft_radix(odd) != 2, "an odd part in `FFT_ODD_PARTS` has a factor past 7");
            odd /= fft_radix(odd);
            count += 1;
        }
        if count > most {
            most = count;
        }
        part += 1;
    }
    most
};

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
    debug_assert!(n.is_power_of_two(), "a transform size is an odd part in `FFT_ODD_PARTS` times a power of two");
    (outer, n)
}

#[inline(always)]
fn stage_tw_len(radix: usize, len: usize) -> usize {
    (radix - 1) * (len / radix)
}

// Block-anchored SIMD root generation (<= 1.5 ULP, zero drift).
const ANCHOR_BLOCK: usize = 64;

#[inline(always)]
pub(crate) unsafe fn scale_complex_on<V: Lanes>(src: &[Complex], dst: &mut [Complex], anchor: Complex) {
    debug_assert!(src.len() == dst.len());
    let len = src.len();
    let whole = len - len % V::N;
    let a = (V::splat(anchor.re), V::splat(anchor.im));
    let (sp, dp) = (src.as_ptr(), dst.as_mut_ptr());
    let mut i = 0;
    while i < whole {
        let (yr, yi) = cmul(V::load_complex(sp.add(i)), a);
        V::store_complex(dp.add(i), yr, yi);
        i += V::N;
    }
    while i < len {
        *dp.add(i) = *sp.add(i) * anchor;
        i += 1;
    }
}

by_arch!(fn scale_complex<>(src: &[Complex], dst: &mut [Complex], anchor: Complex) => scale_complex_on);

#[inline(always)]
unsafe fn sqr_complex_on<V: Lanes>(src: &[Complex], dst: &mut [Complex]) {
    debug_assert!(src.len() == dst.len());
    let len = src.len();
    let whole = len - len % V::N;
    let (sp, dp) = (src.as_ptr(), dst.as_mut_ptr());
    let mut i = 0;
    while i < whole {
        let (yr, yi) = csqr(V::load_complex(sp.add(i)));
        V::store_complex(dp.add(i), yr, yi);
        i += V::N;
    }
    while i < len {
        let x = *sp.add(i);
        *dp.add(i) = x * x;
        i += 1;
    }
}

by_arch!(fn sqr_complex<>(src: &[Complex], dst: &mut [Complex]) => sqr_complex_on);

#[inline(always)]
unsafe fn mul_complex_on<V: Lanes>(a: &[Complex], b: &[Complex], dst: &mut [Complex]) {
    debug_assert!(a.len() == b.len() && a.len() == dst.len());
    let len = a.len();
    let whole = len - len % V::N;
    let (ap, bp, dp) = (a.as_ptr(), b.as_ptr(), dst.as_mut_ptr());
    let mut i = 0;
    while i < whole {
        let (yr, yi) = cmul(V::load_complex(ap.add(i)), V::load_complex(bp.add(i)));
        V::store_complex(dp.add(i), yr, yi);
        i += V::N;
    }
    while i < len {
        *dp.add(i) = *ap.add(i) * *bp.add(i);
        i += 1;
    }
}

by_arch!(fn mul_complex<>(a: &[Complex], b: &[Complex], dst: &mut [Complex]) => mul_complex_on);

fn fill_anchored(base: &[Complex], dst: &mut [Complex], anchor_at: impl Fn(usize) -> Complex) {
    let mut off = 0;
    for chunk in dst.chunks_mut(ANCHOR_BLOCK) {
        scale_complex(&base[..chunk.len()], chunk, anchor_at(off));
        off += chunk.len();
    }
}

// Fill `dst[j] = root(j)`: the first `ANCHOR_BLOCK` directly, the rest anchored on them.
fn fill_roots(dst: &mut [Complex], root: impl Fn(usize) -> Complex) {
    let head = dst.len().min(ANCHOR_BLOCK);
    for (j, slot) in dst[..head].iter_mut().enumerate() {
        *slot = root(j);
    }
    if dst.len() > ANCHOR_BLOCK {
        let (base, rest) = dst.split_at_mut(ANCHOR_BLOCK);
        fill_anchored(base, rest, |off| root(ANCHOR_BLOCK + off));
    }
}

// Fill `dst[j] = unit_root(j, n)`.
fn fill_powers(n: usize, dst: &mut [Complex]) {
    fill_roots(dst, |j| unit_root(j, n));
}

// The head of `n`'s first outer stage table that holds `unit_root(j, n)` exactly (`fill_powers`'s
// direct part; past it the roots are anchored). Empty for a power of two.
pub(crate) fn exact_roots(tw: &impl Tables, n: usize) -> &[Complex] {
    match fft_radix(n) {
        2 => &[],
        radix => &tw.stage(radix, n)[..(n / radix).min(ANCHOR_BLOCK)],
    }
}

// A power-of-two core's split: whether its `log2` is odd (a radix-2 top layer over `core / 2`
// points) and the even-log2 size its radix-4 layers cover.
const fn core_split(core: usize) -> (bool, usize) {
    let odd_log = !core.trailing_zeros().is_multiple_of(2);
    (odd_log, if odd_log { core / 2 } else { core })
}

// Fill outer stage `(radix, len)`: legs `1..radix` of length `len / radix`.
fn fill_stage(radix: usize, len: usize, dst: &mut [Complex]) {
    let m = len / radix;
    debug_assert!(dst.len() == (radix - 1) * m);
    let (leg1, rest) = dst.split_at_mut(m);
    fill_powers(len, leg1);
    let (leg2, mut rem) = rest.split_at_mut(m);
    sqr_complex(leg1, leg2);
    let mut prev: &[Complex] = leg2;
    while !rem.is_empty() {
        let (cur, tail) = rem.split_at_mut(m);
        mul_complex(prev, leg1, cur);
        prev = cur;
        rem = tail;
    }
}

// Fill radix-4 core layers from `have_size` up to `target_size` (both powers of 4 >= 4).
fn fill_core_even(have_size: usize, target_size: usize, dst: &mut [Complex]) {
    debug_assert!(have_size >= 4 && target_size >= 4 && dst.len() == target_size - 4);
    let mut q = have_size;
    while 4 * q <= target_size {
        let (w1, rest) = dst[q - 4..4 * q - 4].split_at_mut(q);
        let (w2, w3) = rest.split_at_mut(q);
        fill_powers(4 * q, w1);
        sqr_complex(w1, w2);
        mul_complex(w1, w2, w3);
        q *= 4;
    }
}

// Fill bit-reversed core roots for `Product` recombination (`m = o * 2^t`, `t >= 1`).
fn fill_recombine_tw(m: usize, dst: &mut [Complex]) {
    debug_assert!(m >= 2 && m.is_multiple_of(2) && dst.len() == recombine_tw_len(m));
    let bits = m.trailing_zeros();
    let core = 1usize << bits;
    if m != core {
        return fill_roots(dst, |q| unit_root(turned_bits(q, bits), core));
    }
    dst[0] = Complex::ONE;
    let mut base_r = [Complex::ZERO; ANCHOR_BLOCK];
    for (r, slot) in base_r[..core.min(ANCHOR_BLOCK)].iter_mut().enumerate() {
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
            fill_anchored(&base_r, sub, |off| unit_root(turned_bits(2 * h + off, bits), core));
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
        let need = n.saturating_sub(1);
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
        let (odd_log, even_size) = core_split(core);
        let top_rad2 = if odd_log {
            let h = core / 2;
            fill_powers(core, &mut buf[at..at + h]);
            let span = (at, h);
            at += h;
            span
        } else {
            (at, 0)
        };
        let even_len = even_size.saturating_sub(4);
        debug_assert!(at + even_len <= need);
        if even_len > 0 {
            fill_core_even(4, even_size, &mut buf[at..at + even_len]);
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
        let (c_buf, r_buf) = as_complex_mut(&mut words[..need_words]).split_at_mut(m.saturating_sub(1));
        let complex = SliceFftTwiddles::build(m, c_buf);
        let r_len = recombine_tw_len(m);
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
#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct AlignedBlock([Complex; 4]);

#[cfg(feature = "std")]
struct DynFftTables {
    core_even: Option<Arc<Vec<AlignedBlock>>>,
    top_rad2: [Option<Arc<Vec<Complex>>>; MAX_TWOS / 2],
    stages: [[Option<Arc<Vec<Complex>>>; MAX_TWOS]; FFT_ODD_PARTS.len() - 1],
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
        let (odd_log, even_size) = core_split(core);
        let core_even = if even_size > 4 {
            Some(Arc::clone(self.core_even.as_ref().filter(|t| t.len() * 4 >= even_size - 4)?))
        } else {
            None
        };
        let top_rad2 = if odd_log {
            Some(Arc::clone(self.top_rad2[(core.trailing_zeros() as usize) / 2].as_ref()?))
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

    fn ensure_fft(&mut self, outer: [(usize, usize); MAX_STAGES], core: usize) {
        let (odd_log, even_size) = core_split(core);
        if even_size > 4 {
            let have_size = self.core_even.as_ref().map_or(4, |t| t.len() * 4 + 4);
            if even_size > have_size {
                let mut grown = vec![AlignedBlock([Complex::ZERO; 4]); (even_size - 4) / 4];
                if let Some(old) = &self.core_even {
                    grown[..old.len()].copy_from_slice(old);
                }
                // SAFETY: `AlignedBlock` is `#[repr(C, align(64))]` over `[Complex; 4]`.
                let dst = unsafe { core::slice::from_raw_parts_mut(grown.as_mut_ptr() as *mut Complex, grown.len() * 4) };
                fill_core_even(have_size, even_size, dst);
                self.core_even = Some(Arc::new(grown));
            }
        }
        if odd_log {
            let slot = (core.trailing_zeros() as usize) / 2;
            self.top_rad2[slot].get_or_insert_with(|| {
                let mut tbl = vec![Complex::ZERO; core / 2];
                fill_powers(core, &mut tbl);
                Arc::new(tbl)
            });
        }
        for (radix, len) in outer {
            if radix != 0 {
                let (kind, twos) = stage_slot(len);
                self.stages[kind][twos].get_or_insert_with(|| {
                    let mut tbl = vec![Complex::ZERO; stage_tw_len(radix, len)];
                    fill_stage(radix, len, &mut tbl);
                    Arc::new(tbl)
                });
            }
        }
    }
}

#[cfg(feature = "std")]
type OuterTable = Option<((usize, usize), Arc<Vec<Complex>>)>;

/// Cached twiddle table handles from the process-global cache (`std` feature).
#[cfg(feature = "std")]
#[derive(Clone)]
pub struct DynFftTwiddles {
    core_even: Option<Arc<Vec<AlignedBlock>>>,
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
        self.core_even.as_deref().map_or(&[], |v| {
            // SAFETY: `AlignedBlock` is `#[repr(C, align(64))]` over `[Complex; 4]`.
            unsafe { core::slice::from_raw_parts(v.as_ptr() as *const Complex, v.len() * 4) }
        })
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
    cache.ensure_fft(outer, core);
    cache.handles(outer, core).unwrap()
}

#[cfg(feature = "std")]
pub(crate) fn dyn_product_tables(m: usize) -> (DynFftTwiddles, Arc<Vec<Complex>>) {
    #[cfg(all(test, feature = "std"))]
    CACHE_FETCHES.with(|f| f.set(f.get() + 1));
    let (outer, core) = stages(m);
    let twos = m.trailing_zeros() as usize;
    let kind = usize::from(m != (1usize << twos));
    {
        let cache = DYN_FFT_CACHE.read().unwrap_or_else(|e| e.into_inner());
        if let (Some(tw), Some(rec)) = (cache.handles(outer, core), cache.recombine[kind][twos].as_ref()) {
            return (tw, Arc::clone(rec));
        }
    }
    let mut cache = DYN_FFT_CACHE.write().unwrap_or_else(|e| e.into_inner());
    cache.ensure_fft(outer, core);
    let rec = Arc::clone(cache.recombine[kind][twos].get_or_insert_with(|| {
        let mut tbl = vec![Complex::ZERO; recombine_tw_len(m)];
        fill_recombine_tw(m, &mut tbl);
        Arc::new(tbl)
    }));
    (cache.handles(outer, core).unwrap(), rec)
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
