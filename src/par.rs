//! Rayon-backed parallelism primitives with zero-overhead `#![no_std]` / `wasm32` / 1-thread fallbacks.
//!
//! Every public entry point computes a thread budget via [`effective_threads`], which fast-paths
//! `threads <= 1` without touching `rayon` (guaranteeing zero pool initialization and zero heap
//! allocations for `Tuning::preset(1)` / `Tuning::default()`). All multi-task primitives are built
//! on recursive binary `rayon::join` so they allocate nothing on a warm pool, respect the exact
//! graduated worker count `workers`, and combine reductions deterministically left-to-right.
//!
//! **Inlining safety (`CLAUDE.md`):** never invoke any function in this module from inside a
//! `#[target_feature]` (`*_on`) function; orchestrate parallelism in plain functions and call
//! `by_arch!`-dispatched kernels inside each parallel task.

use crate::Tuning;

/// Maximum worker fan-out supported by stack-resident per-worker scratch arrays (zero heap).
pub(crate) const MAX_WORKERS: usize = 64;

/// Over-decomposition factor for dynamic work stealing on heterogeneous Apple Silicon (4P+4E)
/// rayon pools: splitting into finer stealable leaves keeps fast P-cores busy instead of stalling
/// barriers on ~2.5-3x slower E-core stragglers, with zero heap allocation and deterministic merges.
const STEAL_OVER: usize = if cfg!(all(target_arch = "aarch64", target_os = "macos")) { 4 } else { 1 };

/// Whether `workers` on the active rayon pool should over-decompose for heterogeneous work
/// stealing. Only activates on Apple Silicon when `workers` already uses more than half the pool
/// (e.g., `6t`/`8t` on an 8-core M1 or `4t` on a 4-thread pool), so smaller explicit thread caps
/// (`Tuning::preset(2)` or `Tuning::preset(4)` on an 8-thread pool) stay bounded to `workers`
/// tasks instead of waking idle E-cores.
#[inline(always)]
pub(crate) fn should_steal(workers: usize) -> bool {
    STEAL_OVER > 1 && workers >= 2 && workers.saturating_mul(2) > pool_threads()
}

/// Task count for dynamic work stealing over `count` work units with `workers` budget, explicit
/// `steal` opt-in (derived from `should_steal(effective_threads(t))` so `par::pair` sub-budgets
/// inherit full-pool stealing while explicit lower thread caps stay bounded), and at least
/// `min_grain` units per over-decomposed task, clamped to `[1, MAX_WORKERS]`.
#[inline(always)]
pub(crate) fn steal_tasks_if(count: usize, workers: usize, min_grain: usize, steal: bool) -> usize {
    let w = workers.min(count).clamp(1, MAX_WORKERS);
    if !steal || STEAL_OVER <= 1 || w <= 1 {
        return w;
    }
    let max_by_grain = count / min_grain.max(1);
    w.saturating_mul(STEAL_OVER).min(max_by_grain).max(w).min(count).clamp(1, MAX_WORKERS)
}

/// Task count for dynamic work stealing over `count` work units with `workers` budget and at least
/// `min_grain` units per over-decomposed task, clamped to `[1, MAX_WORKERS]`.
#[inline(always)]
pub(crate) fn steal_tasks(count: usize, workers: usize, min_grain: usize) -> usize {
    let w = workers.min(count).clamp(1, MAX_WORKERS);
    steal_tasks_if(count, w, min_grain, should_steal(w))
}

/// Cache-line-safe complex-point alignment for parallel slab splits (16 `Complex` = 256 bytes:
/// multiple of 64 B x86 lines, 128 B Apple Silicon lines, and max SIMD width 8).
pub(crate) const PAR_SLAB_ALIGN: usize = 16;

/// Active thread budget for `t`: `1` in `#![no_std]`, without the `rayon` feature, on `wasm32`, or
/// whenever `t.threads <= 1`; otherwise `t.threads.min(rayon::current_num_threads())`, clamped to
/// `[1, MAX_WORKERS]`.
#[inline(always)]
pub(crate) fn effective_threads(t: &Tuning) -> usize {
    #[cfg(all(feature = "rayon", not(target_arch = "wasm32")))]
    {
        if t.threads <= 1 {
            return 1;
        }
        t.threads.min(rayon::current_num_threads()).clamp(1, MAX_WORKERS)
    }
    #[cfg(not(all(feature = "rayon", not(target_arch = "wasm32"))))]
    {
        let _ = t;
        1
    }
}

/// Active rayon pool thread count (`1` when `rayon` is disabled or on `wasm32`).
/// Callers must only invoke this when `budget >= 2` so `Tuning::preset(1)` never initializes rayon.
#[inline(always)]
pub(crate) fn pool_threads() -> usize {
    #[cfg(all(feature = "rayon", not(target_arch = "wasm32")))]
    {
        rayon::current_num_threads()
    }
    #[cfg(not(all(feature = "rayon", not(target_arch = "wasm32"))))]
    {
        1
    }
}

/// Whether the current thread is already executing inside a rayon worker pool (zero wakeup cost).
/// Callers must only invoke this when `budget >= 2` so `Tuning::preset(1)` never touches rayon TLS.
#[inline(always)]
pub(crate) fn in_worker_pool() -> bool {
    #[cfg(all(feature = "rayon", not(target_arch = "wasm32")))]
    {
        rayon::current_thread_index().is_some()
    }
    #[cfg(not(all(feature = "rayon", not(target_arch = "wasm32"))))]
    {
        false
    }
}

/// Graduated worker count for a single FFT of `n` complex points under `budget` and `t`.
#[inline(always)]
pub(crate) fn fft_workers(n: usize, budget: usize, t: &Tuning) -> usize {
    if budget <= 1 {
        return 1;
    }
    let Some(from) = t.par_fft_from else {
        return 1;
    };
    let min_n = if !in_worker_pool() && pool_threads() > 8 {
        from.saturating_add(from / 3)
    } else {
        from
    };
    if n < min_n {
        return 1;
    }
    (n / t.par_fft_grain).max(2).min(budget)
}

/// Graduated worker count for a linear pre-/post-transform pass of `weighted_work` normalized units
/// under `budget` and `t`. Uses a finer per-worker grain (`from / 4`) once past the entry threshold
/// so medium buffers (e.g., 65,536 points) saturate all 6+ cores instead of stalling at 4 workers,
/// lowers the entry floor when already inside a `par::enter` scope (zero futex wakeup), and raises
/// the cold-entry floor on large/SMT pools (`> 8` pool threads) to avoid wakeup regressions.
#[inline(always)]
pub(crate) fn linear_workers(weighted_work: usize, budget: usize, t: &Tuning) -> usize {
    if budget <= 1 {
        return 1;
    }
    let Some(from) = t.par_linear_from else {
        return 1;
    };
    let min_work = if in_worker_pool() {
        (from / if STEAL_OVER > 1 { 4 } else { 2 }).max(1)
    } else if pool_threads() > 8 {
        from.saturating_add(from / 2)
    } else {
        from
    };
    if weighted_work < min_work {
        return 1;
    }
    let grain = (from / if STEAL_OVER > 1 { 8 } else { 4 }).max(1);
    (weighted_work / grain).clamp(2, budget)
}

/// Whether a chunked lopsided product of `num_chunks` chunks (each `mc` packed complex points,
/// `m_whole` whole-product complex points, `w_fit` worker slots fitting in scratch) should execute
/// band-parallel under `budget` and `t`. Gating large/SMT pools on the invariant `m_whole` prevents
/// `search_chunk_plan_par` from picking pathologically small chunks just to inflate `num_chunks * mc`.
#[cfg(feature = "std")]
#[inline(always)]
pub(crate) fn may_chunk_par(
    num_chunks: usize,
    mc: usize,
    m_whole: usize,
    w_fit: usize,
    budget: usize,
    t: &Tuning,
) -> bool {
    if budget < 2 || num_chunks < 2 || w_fit < 2 {
        return false;
    }
    let Some(from) = t.par_chunk_from else {
        return false;
    };
    if !in_worker_pool() && pool_threads() > 8 && m_whole < from.saturating_mul(2) {
        return false;
    }
    num_chunks.saturating_mul(mc) >= from
}

/// Upper point ceiling for 2-way forward pairing (`par_pair`) once single-FFT parallelism already
/// reaches `>= 4` workers: two concurrent `>= 262,144`-point buffers (`>= 8 MiB` data plus `4 MiB`
/// twiddles) overflow typical desktop L3 caches, whereas running the two forwards sequentially on
/// all workers stays L3-resident and saturates every core.
const PAR_PAIR_L3_CAP: usize = 262_144;

/// Whether two independent forward transforms of `points` complex points should run in parallel.
#[inline(always)]
pub(crate) fn may_pair(points: usize, budget: usize, t: &Tuning) -> bool {
    budget >= 2
        && t.par_pair_from.is_some_and(|from| points >= from)
        && !(points >= PAR_PAIR_L3_CAP && fft_workers(points, budget, t) >= 4)
}

/// Enter the active rayon worker pool once for a multi-stage parallel operation when `parallel` is
/// true and the caller is not already on a rayon worker thread. Avoids repeated `in_worker_cold`
/// futex round-trips and cross-core L2 bounces back to the caller thread across sequential phases.
#[inline(always)]
pub(crate) fn enter<R: Send>(parallel: bool, f: impl FnOnce() -> R + Send) -> R {
    #[cfg(all(feature = "rayon", not(target_arch = "wasm32")))]
    if parallel && rayon::current_thread_index().is_none() {
        return rayon::scope(|_| f());
    }
    let _ = parallel;
    f()
}

/// Run `a` and `b` concurrently via `rayon::join` when `parallel` is true, else sequentially.
#[inline(always)]
pub(crate) fn join<A, B, RA, RB>(parallel: bool, a: A, b: B) -> (RA, RB)
where
    A: FnOnce() -> RA + Send,
    B: FnOnce() -> RB + Send,
    RA: Send,
    RB: Send,
{
    #[cfg(all(feature = "rayon", not(target_arch = "wasm32")))]
    if parallel {
        return rayon::join(a, b);
    }
    let _ = parallel;
    (a(), b())
}

/// Partition `0..count` into `w = workers.min(count).clamp(1, MAX_WORKERS)` balanced contiguous
/// ranges and run `f(worker_idx, lo, hi)` on each, returning the actual worker count `w` used.
#[cfg(any(feature = "std", all(feature = "rayon", not(target_arch = "wasm32"))))]
#[inline(always)]
pub(crate) fn for_each_range<F>(count: usize, workers: usize, f: F) -> usize
where
    F: Fn(usize, usize, usize) + Sync,
{
    for_each_range_tasks(count, workers.min(count).clamp(1, MAX_WORKERS), f)
}

/// Like [`for_each_range`], over-decomposing up to `STEAL_OVER * workers` tasks (each at least
/// `min_grain` units, clamped to `MAX_WORKERS`) when `steal` is enabled.
#[inline(always)]
pub(crate) fn for_each_range_grain_if<F>(count: usize, workers: usize, min_grain: usize, steal: bool, f: F) -> usize
where
    F: Fn(usize, usize, usize) + Sync,
{
    if count == 0 {
        return 0;
    }
    for_each_range_tasks(count, steal_tasks_if(count, workers, min_grain, steal), f)
}

/// Like [`for_each_range`], over-decomposing up to `STEAL_OVER * workers` tasks (each at least
/// `min_grain` units, clamped to `MAX_WORKERS`) for dynamic work stealing on heterogeneous pools.
#[inline(always)]
pub(crate) fn for_each_range_grain<F>(count: usize, workers: usize, min_grain: usize, f: F) -> usize
where
    F: Fn(usize, usize, usize) + Sync,
{
    if count == 0 {
        return 0;
    }
    for_each_range_tasks(count, steal_tasks(count, workers, min_grain), f)
}

#[inline(always)]
fn for_each_range_tasks<F>(count: usize, w: usize, f: F) -> usize
where
    F: Fn(usize, usize, usize) + Sync,
{
    if count == 0 {
        return 0;
    }
    if w <= 1 {
        f(0, 0, count);
        return 1;
    }
    #[cfg(all(feature = "rayon", not(target_arch = "wasm32")))]
    {
        fn split<F: Fn(usize, usize, usize) + Sync>(w_base: usize, w: usize, lo: usize, hi: usize, f: &F) {
            if w <= 1 || hi - lo <= 1 {
                f(w_base, lo, hi);
                return;
            }
            let w_left = w / 2;
            let w_right = w - w_left;
            let mid = lo + ((hi - lo) as u128 * w_left as u128 / w as u128) as usize;
            rayon::join(
                || split(w_base, w_left, lo, mid, f),
                || split(w_base + w_left, w_right, mid, hi, f),
            );
        }
        split(0, w, 0, count, &f);
        w
    }
    #[cfg(not(all(feature = "rayon", not(target_arch = "wasm32"))))]
    {
        f(0, 0, count);
        1
    }
}

/// Partition `0..count` into up to `workers` balanced contiguous ranges, run `f(lo, hi) -> T` on
/// each, and reduce left-to-right via `merge`.
#[inline(always)]
pub(crate) fn reduce_range<T, F, M>(count: usize, workers: usize, f: F, merge: M) -> T
where
    T: Send,
    F: Fn(usize, usize) -> T + Sync,
    M: Fn(T, T) -> T + Sync,
{
    reduce_range_tasks(count, workers.min(count).clamp(1, MAX_WORKERS), f, merge)
}

/// Like [`reduce_range`], over-decomposing up to `STEAL_OVER * workers` tasks (each at least
/// `min_grain` units, clamped to `MAX_WORKERS`) for dynamic work stealing on heterogeneous pools.
#[inline(always)]
pub(crate) fn reduce_range_grain<T, F, M>(count: usize, workers: usize, min_grain: usize, f: F, merge: M) -> T
where
    T: Send,
    F: Fn(usize, usize) -> T + Sync,
    M: Fn(T, T) -> T + Sync,
{
    if count == 0 {
        return f(0, 0);
    }
    reduce_range_tasks(count, steal_tasks(count, workers, min_grain), f, merge)
}

#[inline(always)]
fn reduce_range_tasks<T, F, M>(count: usize, w: usize, f: F, merge: M) -> T
where
    T: Send,
    F: Fn(usize, usize) -> T + Sync,
    M: Fn(T, T) -> T + Sync,
{
    if count == 0 {
        return f(0, 0);
    }
    if w <= 1 {
        return f(0, count);
    }
    #[cfg(all(feature = "rayon", not(target_arch = "wasm32")))]
    {
        fn split<T, F, M>(w: usize, lo: usize, hi: usize, f: &F, merge: &M) -> T
        where
            T: Send,
            F: Fn(usize, usize) -> T + Sync,
            M: Fn(T, T) -> T + Sync,
        {
            if w <= 1 || hi - lo <= 1 {
                return f(lo, hi);
            }
            let w_left = w / 2;
            let w_right = w - w_left;
            let mid = lo + ((hi - lo) as u128 * w_left as u128 / w as u128) as usize;
            let (l, r) = rayon::join(
                || split(w_left, lo, mid, f, merge),
                || split(w_right, mid, hi, f, merge),
            );
            merge(l, r)
        }
        split(w, 0, count, &f, &merge)
    }
    #[cfg(not(all(feature = "rayon", not(target_arch = "wasm32"))))]
    {
        let _ = merge;
        f(0, count)
    }
}

/// Run `f` on every `chunk_len`-sized sub-slice of `buf` (`buf.len()` a multiple of `chunk_len`),
/// fanning out up to `STEAL_OVER * workers` tasks via recursive `rayon::join` when `steal` is set.
#[inline(always)]
pub(crate) fn for_each_chunk_mut<T, F>(buf: &mut [T], chunk_len: usize, workers: usize, steal: bool, f: F)
where
    T: Send,
    F: Fn(&mut [T]) + Sync,
{
    debug_assert!(chunk_len > 0 && buf.len().is_multiple_of(chunk_len));
    let blocks = buf.len() / chunk_len;
    if blocks == 0 {
        return;
    }
    let w = steal_tasks_if(blocks, workers, 1, steal);
    if w <= 1 {
        for blk in buf.chunks_exact_mut(chunk_len) {
            f(blk);
        }
        return;
    }
    #[cfg(all(feature = "rayon", not(target_arch = "wasm32")))]
    {
        fn split<T: Send, F: Fn(&mut [T]) + Sync>(buf: &mut [T], chunk_len: usize, w: usize, f: &F) {
            let blocks = buf.len() / chunk_len;
            if w <= 1 || blocks <= 1 {
                for blk in buf.chunks_exact_mut(chunk_len) {
                    f(blk);
                }
                return;
            }
            let w_left = w / 2;
            let w_right = w - w_left;
            let b_left = (blocks * w_left / w).max(1).min(blocks - 1);
            let (left, right) = buf.split_at_mut(b_left * chunk_len);
            rayon::join(
                || split(left, chunk_len, w_left, f),
                || split(right, chunk_len, w_right, f),
            );
        }
        split(buf, chunk_len, w, &f);
    }
    #[cfg(not(all(feature = "rayon", not(target_arch = "wasm32"))))]
    for blk in buf.chunks_exact_mut(chunk_len) {
        f(blk);
    }
}

/// Partition `buf` into up to `STEAL_OVER * workers` contiguous slices aligned to `slab` elements
/// (keeping any trailing `< slab` remainder attached to the final slice) and run
/// `f(start_idx, slice)` on each.
#[inline(always)]
pub(crate) fn for_each_slab_mut<T, F>(buf: &mut [T], slab: usize, workers: usize, f: F)
where
    T: Send,
    F: Fn(usize, &mut [T]) + Sync,
{
    debug_assert!(slab > 0);
    let slabs = buf.len() / slab;
    let min_slabs = 1024usize.div_ceil(slab).max(1);
    let w = steal_tasks(slabs, workers, min_slabs);
    if w <= 1 || slabs < 2 {
        f(0, buf);
        return;
    }
    #[cfg(all(feature = "rayon", not(target_arch = "wasm32")))]
    {
        fn split<T: Send, F: Fn(usize, &mut [T]) + Sync>(base: usize, buf: &mut [T], slab: usize, w: usize, f: &F) {
            let slabs = buf.len() / slab;
            if w <= 1 || slabs < 2 {
                f(base, buf);
                return;
            }
            let w_left = w / 2;
            let w_right = w - w_left;
            let s_left = ((slabs as u128 * w_left as u128) / w as u128) as usize;
            let mid = s_left.clamp(1, slabs - 1) * slab;
            let (left, right) = buf.split_at_mut(mid);
            rayon::join(|| split(base, left, slab, w_left, f), || split(base + mid, right, slab, w_right, f));
        }
        split(0, buf, slab, w, &f);
    }
    #[cfg(not(all(feature = "rayon", not(target_arch = "wasm32"))))]
    f(0, buf);
}

/// Partition `buf` into up to `STEAL_OVER * workers` contiguous slices aligned to `slab` elements
/// (keeping any trailing `< slab` remainder attached to the final slice), run
/// `f(start_idx, slice) -> R` on each, and reduce left-to-right via `merge`.
#[inline(always)]
pub(crate) fn reduce_slab_mut<T, R, F, M>(buf: &mut [T], slab: usize, workers: usize, f: F, merge: M) -> R
where
    T: Send,
    R: Send,
    F: Fn(usize, &mut [T]) -> R + Sync,
    M: Fn(R, R) -> R + Sync,
{
    debug_assert!(slab > 0);
    let slabs = buf.len() / slab;
    let min_slabs = 1024usize.div_ceil(slab).max(1);
    let w = steal_tasks(slabs, workers, min_slabs);
    if w <= 1 || slabs < 2 {
        return f(0, buf);
    }
    #[cfg(all(feature = "rayon", not(target_arch = "wasm32")))]
    {
        fn split<T, R, F, M>(base: usize, buf: &mut [T], slab: usize, w: usize, f: &F, merge: &M) -> R
        where
            T: Send,
            R: Send,
            F: Fn(usize, &mut [T]) -> R + Sync,
            M: Fn(R, R) -> R + Sync,
        {
            let slabs = buf.len() / slab;
            if w <= 1 || slabs < 2 {
                return f(base, buf);
            }
            let w_left = w / 2;
            let w_right = w - w_left;
            let s_left = ((slabs as u128 * w_left as u128) / w as u128) as usize;
            let mid = s_left.clamp(1, slabs - 1) * slab;
            let (left, right) = buf.split_at_mut(mid);
            let (l, r) = rayon::join(
                || split(base, left, slab, w_left, f, merge),
                || split(base + mid, right, slab, w_right, f, merge),
            );
            merge(l, r)
        }
        split(0, buf, slab, w, &f, &merge)
    }
    #[cfg(not(all(feature = "rayon", not(target_arch = "wasm32"))))]
    {
        let _ = merge;
        f(0, buf)
    }
}

/// `Send + Sync` wrapper around a read-only raw pointer for disjoint parallel reads.
pub(crate) struct SendPtr<T>(pub *const T);
impl<T> Copy for SendPtr<T> {}
impl<T> Clone for SendPtr<T> {
    #[inline(always)]
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> SendPtr<T> {
    #[inline(always)]
    pub(crate) fn get(self) -> *const T {
        self.0
    }
}
// SAFETY: callers only dereference through `SendPtr` for immutable shared buffers alive across the join.
unsafe impl<T: Sync> Send for SendPtr<T> {}
unsafe impl<T: Sync> Sync for SendPtr<T> {}

/// `Send + Sync` wrapper around a mutable raw pointer for disjoint strided parallel writes.
pub(crate) struct SendMutPtr<T>(pub *mut T);
impl<T> Copy for SendMutPtr<T> {}
impl<T> Clone for SendMutPtr<T> {
    #[inline(always)]
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> SendMutPtr<T> {
    #[inline(always)]
    pub(crate) fn get(self) -> *mut T {
        self.0
    }
}
// SAFETY: callers guarantee every parallel task accesses a disjoint set of indices within the buffer.
unsafe impl<T: Send> Send for SendMutPtr<T> {}
unsafe impl<T: Send> Sync for SendMutPtr<T> {}
