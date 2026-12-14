# x86-64 Threading Validation & Tuning Handoff (`bigbits-fft`)

> **Target commit:** `b7b65ad` (baseline prior to threading changes: `267a32f`)
> **Target machine:** x86-64 Linux (Intel Core i7-8750H AVX2+FMA 6c/12t, or any x86-64 / hybrid Intel/AMD Linux box)
> **Scope:** Validate and, if needed, fine-tune the x86-64 side of the unified threading changes implemented in `b7b65ad` (see `docs/fft-vs-ntt-threading.md` §6 Part A & §9). **Delete this file once all steps below are complete and `docs/fft-vs-ntt-threading.md` §8 is updated.**

---

## 1. Context & Non-Negotiable Constraints

Commit `b7b65ad` landed the following changes (already verified on Apple M1 via `scripts/gate.sh` 28/28 PASS, Rosetta x86-64, and WASI SIMD):

1. **Preset thresholds (`src/preset.rs`):**
   - Raised `par_fft_grain` from `4_096` to `16_384` (all targets).
   - Lowered `par_pair_from` from `Some(32_768)` to `Some(16_384)` (all targets), keeping x86-64 `par_fft_from = Some(24_576)`, `par_chunk_from = Some(6_144)`, `par_linear_from = Some(32_768)`.
   - Scoped `leaf_log = 12` and `line = 128` to Apple Silicon (`aarch64-apple-darwin`); x86-64 and generic AArch64 keep `leaf_log = 10` and `line = 64`.
2. **Runtime topology & stealing (`src/par.rs`):**
   - Added zero-heap `fast_cores()` / `pool_has_slow_cores(pool)`: on Linux x86-64 checks `CPUID.(EAX=7, ECX=0):EDX[15]` (`HYBRID`, skipping SGX) and reads `/sys/devices/cpu_core/cpus` on the stack if hybrid; returns `usize::MAX` on homogeneous CPUs (like i7-8750H).
   - Split `fft_workers` / `fft_workers_for(n, budget, t, in_pool)`: cold standalone transforms use `par_fft_grain` (`16_384`, plus `+from/3` cold guard when `pool > 8 || pool_has_slow_cores(pool)`), while in-pool transforms inside `Product`/`Convolution` use `par_fft_grain / 2` (`8_192`).
   - Guarded `may_pair` on `pool_has_slow_cores(pool)` (requiring `par_fft_from` on hybrid pools with slow cores, keeping `16_384` on homogeneous pools).
3. **Peel slack & pair-only budget (`src/transform.rs`, `src/product.rs`, `src/convolution.rs`, `src/bound.rs`):**
   - Decoupled `PeelPlan` `min_subblock` from `par_fft_grain` via `peel_min_subblock(t) = ((1 << leaf_log(t)) / 4).max(64)` (`256` on x86-64).
   - Added `leaf_pass_schedule` (never passes `workers > blocks`, enforces steal slack when `should_steal` is active).
   - Gated `may_pair` on `b.is_some()` in `want_enter` (no spurious pool entry on `Product::sqr`), fixed `decompose_packed_par::<true>` work weight, and capped `linear_budget = budget.min(2)` in pair-only `Product` calls.

**Hard invariants (do NOT break):**
- **Zero public API or public `Tuning` field changes** (still 11 public names + `pub mod limb` + 6 public `Tuning` fields).
- **Zero dependencies** under `--no-default-features` and `--no-default-features --features std`, and **zero heap allocations** under `tests/no_heap.rs`, `tests/limb_no_heap.rs`, and warm-pool `tests/threads.rs`.
- **No regressions vs. `1t`** on homogeneous cores (`1, 2, 4, 6`) or SMT (`12`), both warm and cold.
- **No overfitting:** do not chase 2–3% noise or break M1 behavior (`IS_APPLE_ARM` paths).

---

## 2. Pre-Flight Check

Run from the `bigbits-fft` repository root and verify the machine is idle before benchmarking:

```bash
git status
git log -n 2 --oneline
lscpu | head -n 25
ps -Ao pcpu,comm --sort=-pcpu | head -n 10
```

Confirm `HEAD` includes `b7b65ad` and no other heavy CPU process is running.

---

## 3. Step 1 — Native x86-64 Correctness Gate

Run all correctness, `no_heap`, `no_std`, thread bit-identity, and SIMD-compiled-in suites (plus `scripts/gate.sh` if WASI/cross targets are installed):

```bash
cargo test
cargo test --release
cargo test --release --test threads
cargo test --test no_heap --test limb_no_heap
cargo test --no-default-features --test no_std
cargo test --no-default-features --features std
cargo test --doc
cargo run --example api_tour

# Compile-time AVX2+FMA / native SIMD builds (catches #[target_feature] / closure / stack issues)
CARGO_TARGET_DIR=target/native RUSTFLAGS="-C target-cpu=native" cargo test --release
CARGO_TARGET_DIR=target/avx2   RUSTFLAGS="-C target-feature=+avx2" cargo test --release

# Clippy & rustdoc (-D warnings)
cargo clippy --all-targets -- -D warnings
cargo clippy --lib --no-default-features -- -D warnings
cargo clippy --all-targets --no-default-features --features std -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --no-default-features
```

Also verify `nm` shows zero out-of-line `_mm256_` calls in the generic release build (matching `scripts/gate.sh`'s `nm-no-avx-closures` step):

```bash
bash scripts/gate.sh --only nm-no-avx-closures
```

**Pass criterion:** Every command above exits `0` with zero warnings and zero test failures. Specifically verify `tests::test_topology_detection_and_target_presets` passes (confirming `fast_cores()` returns `usize::MAX` on homogeneous i7-8750H, or the P-core thread count on a hybrid CPU).

---

## 4. Step 2 — Threading Scaling & Cold-Pool Verification

Use the bench-profile LTO/CGU settings so timings match production builds:

```bash
export CARGO_PROFILE_RELEASE_LTO=thin
export CARGO_PROFILE_RELEASE_CODEGEN_UNITS=1

# A) Scaling monotonicity across physical cores (1, 2, 4, 6) and SMT (12)
#    (Adjust thread list to the host's physical/logical counts if not 6c/12t.)
cargo run --release --example tune_threads -- scaling --threads 1,2,4,6,12

# B) Cold-pool sensitivity (2 ms sleep between calls so rayon workers park in futex)
cargo run --release --example tune_threads -- cold-check --threads 2 --pause-ms 2
cargo run --release --example tune_threads -- cold-check --threads 4 --pause-ms 2
cargo run --release --example tune_threads -- cold-check --threads 6 --pause-ms 2
cargo run --release --example tune_threads -- cold-check --threads 12 --pause-ms 2

# C) Empirical threshold check on this x86-64 host
cargo run --release --example tune_threads -- tune --threads 6
```

Optional A/B against baseline `267a32f` (uses `scripts/ab-bench.sh` in detached worktrees):

```bash
bash scripts/ab-bench.sh 267a32f HEAD
```

---

## 5. Decision Rules (What To Adjust If Anything Regresses)

Inspect the Step 2 outputs against these criteria:

1. **Monotonicity (`scaling`):**
   - On homogeneous physical cores (`1 → 2 → 4 → 6`): adding threads must not regress `fft_fwd`, `conv_cyclic`, `Product::mul`/`sqr`, or `Spectrum` past measurement noise (`≤ 3%`).
   - Specifically verify `32,768`-pt FFTs and `8,192`-limb products do **not** drop behind `2t` or `1t` on `4t`, `6t`, or `12t`.
   - On `12t` (SMT): zero regressions below `1t` at any size.
2. **Cold-pool sensitivity (`cold-check --pause-ms 2`):**
   - Specifically watch **`4,096` limbs (`16,384` pts)** and **`6,000` limbs (`24,576` pts)** where `par_pair_from = Some(16_384)` newly opened 2-way forward pairing.
   - **If `16,384`-pt paired `Product::mul` regresses `> 3%` below `1t` cold on `6t`/`12t` (or `tune_threads tune` places `par_pair_from` at `24_576` on x86-64):**
     - First check whether it only regresses when `pool_threads() > 8` (SMT `12t` futex wakeup). If so, extend `may_pair` in `src/par.rs` to require `from.max(par_fft_from)` when `!in_worker_pool() && pool_threads() > 8` (or raise `par_pair_from` to `Some(24_576)` for `!IS_APPLE_ARM` in `src/preset.rs` if `4t`/`6t` also lose cold).
   - **If `par_fft_grain = 16_384` leaves `32,768`-pt or `65,536`-pt transforms under-utilized on `6t`/`12t` (`> 5%` slower than `12_288` or `8_192`):**
     - Check `tune_threads scaling` with `par_fft_grain = 12_288` vs `16_384` (remembering in-pool calls already use `par_fft_grain / 2 = 8_192`, so only standalone cold `fft_fwd` uses `16_384`).
3. **If you modify any Rust file:**
   - Re-run Step 1 (full correctness + clippy + rustdoc) and Step 2 (confirming the fix).
   - Never change `IS_APPLE_ARM` presets without preserving M1 behavior.

---

## 6. Completion & Cleanup

Once Step 1 and Step 2 pass (with any needed x86-64 preset refinements committed):

1. Update `docs/fft-vs-ntt-threading.md`:
   - Update the top **Status** line to note both Apple M1 and Intel i7-8750H verified.
   - Tick the `bigbits-fft` x86-64 checkboxes in **§8** (and update **§9** with the measured i7-8750H `scaling` & `cold-check` highlights).
2. If `bigbits-ntt` is also checked out alongside `bigbits-fft` and its handoff is complete, optionally run a combined FFT vs. NTT sweep on i7-8750H to note x86-64 dispatch crossovers in §9.3.
3. **Delete this file (`docs/x86-threading-handoff.md`)** and commit the verified changes and doc updates.
