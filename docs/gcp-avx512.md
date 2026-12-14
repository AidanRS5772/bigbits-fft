# Testing & Benchmarking `bigbits-fft` on a GCP AVX-512 VM

This guide covers spinning up a Google Cloud Compute Engine VM with AVX-512 hardware, installing
everything `bigbits-fft` needs (`scripts/gcp-setup.sh`), and running the AVX-512 correctness and
benchmark collection script (`scripts/avx512-bench.sh`).

`bigbits-fft` is CPU-only. Its AVX-512 backend (`src/simd.rs`, `Avx512`) requires **`avx512f`**.

> **Important dispatch note:** Generic x86-64 builds (`RUSTFLAGS=""`) test `Avx512` inside `cargo test`
> (via `cap_lanes`), **but route production and benchmark runs on AVX-512 CPUs back to AVX2+FMA**
> (`simd::routed`) until AVX-512 has dedicated fast hooks. To benchmark `Avx512` itself, you must
> compile with `-C target-feature=+avx512f` or `-C target-cpu=native`—which `scripts/avx512-bench.sh`
> automates alongside an AVX2+FMA build for direct side-by-side comparison.

---

## 1. Choosing a GCP Machine Type

| Machine series | CPU architecture | AVX-512 notes | Best for |
|---|---|---|---|
| **`c4d-standard-8`** | AMD EPYC Turin (Zen 5) | Native 512-bit datapath, no AVX-512 downclocking | Best AVX-512 vs AVX2 benchmarking |
| **`c3d-standard-8`** | AMD EPYC Genoa (Zen 4) | Double-pumped 256-bit, no AVX-512 downclocking | Cost-effective AVX-512 benchmarking |
| **`c4-standard-8`** | Intel Emerald Rapids | Native 512-bit, minimal throttling, DDR5 | Intel AVX-512 benchmarking |
| **`c3-standard-8`** | Intel Sapphire Rapids | Native 512-bit | Intel AVX-512 benchmarking |
| **`g2-standard-4` / `-8`** | Intel Cascade Lake + NVIDIA L4 | Supports `avx512f` + `avx512dq`, but downclocks noticeably under heavy 512-bit SIMD | Sharing one VM with `bigbits-ntt`'s GPU tests |

> **Avoid `n2d` (AMD Milan, AVX2-only)** and **default `n1`** (unless `--min-cpu-platform="Intel Skylake"` is set).
> Note that GCE VMs hide `/sys/devices/system/cpu/intel_pstate/no_turbo` and `cpupower` from the guest;
> `taskset` core pinning still works for single-threaded measurements.

---

## 2. Creating the VM

Use **Ubuntu 24.04 LTS**, a **Spot VM** (`--provisioning-model=SPOT`) to cut cost by ~60–70%, and at
least a **60–80 GB** boot disk (multiple `CARGO_TARGET_DIR` builds take several GiB each):

```bash
gcloud compute instances create bigbits-fft-avx512 \
  --zone=us-central1-a \
  --machine-type=c4d-standard-8 \
  --provisioning-model=SPOT \
  --instance-termination-action=STOP \
  --image-family=ubuntu-2404-lts-amd64 \
  --image-project=ubuntu-os-cloud \
  --boot-disk-size=80GB \
  --boot-disk-type=pd-balanced
```

*(Swap `--machine-type` to `c3d-standard-8`, `c4-standard-8`, or `g2-standard-8` depending on regional
availability and whether you are sharing the VM with `bigbits-ntt`.)*

SSH in (add `-- -A` for SSH agent forwarding if cloning over SSH):

```bash
gcloud compute ssh bigbits-fft-avx512 --zone=us-central1-a -- -A
```

---

## 3. VM Bootstrap (`scripts/gcp-setup.sh`)

Clone the repo and run the setup script once on the VM:

```bash
git clone https://github.com/AidanRS5772/bigbits-fft.git
cd bigbits-fft
./scripts/gcp-setup.sh
```

What `scripts/gcp-setup.sh` installs and checks:
- System build/measurement packages via `apt-get`: `build-essential`, `pkg-config`, `git`, `curl`,
  `ca-certificates`, `python3`, `binutils` (`nm` for the inlining audit), `util-linux` (`lscpu`,
  `taskset`), `rsync`.
- Latest stable Rust toolchain via `rustup` (with `clippy` and `rustfmt`), verifying `rustc >= 1.91`
  (MSRV in `Cargo.toml`).
- `cargo fetch` to pre-download crate dependencies before timing starts.
- Hardware summary confirming `avx512f` (plus `avx2`, `fma`, `bmi2`) in `/proc/cpuinfo`.

Flags:
- `--skip-apt` — skip `apt-get` (if packages are already installed)
- `--skip-rustup` — keep the existing Rust installation
- `--no-fetch` — skip `cargo fetch`

After `gcp-setup.sh` finishes, open a new shell or run `source "$HOME/.cargo/env"` so `cargo` and
`rustc` are on `PATH`.

---

## 4. Running AVX-512 Correctness & Benchmarks (`scripts/avx512-bench.sh`)

```bash
# Quick end-to-end smoke check (~2–4 min): AVX-512 correctness + compact benchmark subset
./scripts/avx512-bench.sh --quick

# Full correctness + full Criterion benchmark comparison (avx2 vs avx512f vs native)
./scripts/avx512-bench.sh
```

### What it tests for correctness
1. **Generic debug (`cargo test`)**: verifies `test_cpu_found_matches_std` (`core` CPUID+XCR0 matches
   `std::is_x86_feature_detected!("avx512f")`), `cap_lanes` across scalar / AVX2 / AVX2+FMA /
   AVX-512F, and all `debug_assert!`s (`.cargo/config.toml` sets `RUST_MIN_STACK=16777216`).
2. **Generic release (`cargo test --release`)**: full precision suite at the proven boundary,
   `tests/threads.rs` bit-identity, `no_heap`, `limb_no_heap`, and `--no-default-features --test no_std`.
3. **Compile-time `+avx512f` (debug, release, `no_std`, and `precision --nocapture`)**: exercises
   `Vector = Avx512` directly without runtime dispatch and captures observed/bound rounding ratios.
4. **Compile-time `target-cpu=native` (release)** and **`+avx2,+fma` (release)**: validates both
   native tuning and the AVX2+FMA benchmark baseline.
5. **Inlining audit (`nm`)**: confirms zero out-of-line `_mm256_` or `_mm512_` symbols in both
   generic and `+avx512f` release `.rlib`s (`by_arch!` closure rule).
6. **Clippy (`-D warnings`)** under `-C target-feature=+avx512f` (with default features and
   `--no-default-features`).

### What it benchmarks and saves
Builds the `fft` Criterion benchmark binary in isolated target directories for each requested build
(default: **`avx2`**, **`avx512f`**, **`native`**; pass `--builds generic,avx2,avx512f,native` to
include generic runtime-dispatch too) and saves Criterion baselines into
`<out>/criterion/` using `--save-baseline <build>`.

Useful options:
- `--only-correctness` — run only the correctness & clippy checks
- `--only-bench` — skip correctness and run only the benchmarks
- `--builds generic,avx2,avx512f,native` — choose which builds to benchmark
- `--filter '<regex>'` — filter Criterion benchmarks (e.g. `--filter '^(complex_fwd_bwd|product_limbs)'`)
- `--full-criterion` — use Criterion's default 3 s warm-up / 5 s measurement (default uses 1 s / 3 s)
- `--out <dir>` — custom output directory (default: `target/avx512-run-<YYYYMMDD-HHMMSS>`)
- `PIN="taskset -c 2"` — pin **single-threaded** benchmark runs (avoid setting `PIN` to a single core
  when running `*_par` parallel benchmark groups)

---

## 5. Collecting Results & Comparing Later

Everything is written to `target/avx512-run-<timestamp>/`:
- `summary.md` — environment details, correctness scorecard, and a side-by-side markdown table of
  `avx2` vs `avx512f` vs `native` medians, speedup ratios, and per-group geometric means.
- `benchmarks.csv` — flat CSV (`benchmark,build,median_ns,mean_ns,std_dev_ns,ci_low_ns,ci_high_ns`)
  for plotting or diffing against future runs.
- `criterion/` — full Criterion baseline data (`--save-baseline avx2`, `avx512f`, `native`). To
  compare a future commit directly against a saved baseline on the same machine, point
  `CRITERION_HOME=<saved>/criterion` and pass `--baseline avx512f`.
- `env.txt` & `logs/` — raw CPU topology, compiler version, and every test/bench log (including
  `logs/avx512f-precision.log`).

Copy the run folder off the VM before stopping/deleting it:

```bash
gcloud compute scp --recurse \
  bigbits-fft-avx512:~/bigbits-fft/target/avx512-run-* \
  ./.prof-opt/ \
  --zone=us-central1-a
```

Then **stop or delete** the VM so it stops billing:

```bash
gcloud compute instances delete bigbits-fft-avx512 --zone=us-central1-a
```
