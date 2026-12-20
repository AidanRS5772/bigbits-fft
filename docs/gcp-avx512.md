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

| Machine series | CPU architecture | Boot disk | AVX-512 & profiling notes | Best for |
|---|---|---|---|---|
| **`c4-standard-8`** | Intel Emerald / Granite Rapids | `hyperdisk-balanced` | Native 512-bit, minimal throttling, DDR5, **supports hardware vPMU (`--performance-monitoring-unit=standard`)** for `perf` | **Testing & profile-driven AVX-512 optimization (recommended)** |
| **`c4d-standard-8`** | AMD EPYC Turin (Zen 5) | `hyperdisk-balanced` | Native 512-bit datapath, zero AVX-512 downclocking; **no GCE vPMU** (software timer profiling only) | AMD Zen 5 AVX-512 vs AVX2 benchmarking |
| **`c3d-standard-8`** | AMD EPYC Genoa (Zen 4) | `pd-balanced` | Double-pumped 256-bit, no AVX-512 downclocking; no vPMU | Cost-effective AMD AVX-512 benchmarking |
| **`c3-standard-8`** | Intel Sapphire Rapids | `pd-balanced` | Native 512-bit; no vPMU | Intel Sapphire Rapids benchmarking |
| **`g2-standard-4` / `-8`** | Intel Cascade Lake + NVIDIA L4 | `pd-balanced` | Supports `avx512f` + `avx512dq`, downclocks noticeably under heavy 512-bit SIMD; no vPMU | Sharing one VM with `bigbits-ntt`'s GPU tests |

> **Important notes:**
> - **Disk types:** `c4` and `c4d` strictly require **`hyperdisk-balanced`** (they reject `pd-balanced`). `c3`, `c3d`, and `g2` use `pd-balanced`.
> - **Hardware counters (vPMU):** Only `c4` exposes hardware PMU counters in GCE (`--performance-monitoring-unit=standard` works on `c4-standard-8`; `enhanced` requires 144 or 288 vCPUs).
> - **Avoid `n2d` (AMD Milan, AVX2-only)** and **default `n1`** (unless `--min-cpu-platform="Intel Skylake"` is set).
> - GCE VMs hide `/sys/devices/system/cpu/intel_pstate/no_turbo` and `cpupower` from the guest; `taskset` core pinning still works for single-threaded measurements.

---

## 2. Creating the VM

Use **Ubuntu 24.04 LTS**, a **Spot VM** (`--provisioning-model=SPOT`) to cut cost by ~60–70%,
`--performance-monitoring-unit=standard` for hardware `perf` counters, and at least an **80 GB**
`hyperdisk-balanced` boot disk (multiple `CARGO_TARGET_DIR` builds take several GiB each):

```bash
gcloud compute instances create bigbits-fft-avx512 \
  --zone=us-central1-a \
  --machine-type=c4-standard-8 \
  --provisioning-model=SPOT \
  --instance-termination-action=STOP \
  --performance-monitoring-unit=standard \
  --image-family=ubuntu-2404-lts-amd64 \
  --image-project=ubuntu-os-cloud \
  --boot-disk-size=80GB \
  --boot-disk-type=hyperdisk-balanced
```

*(For `c4d-standard-8`, omit `--performance-monitoring-unit=standard` and keep `hyperdisk-balanced`.
For `c3-standard-8`, `c3d-standard-8`, or `g2-standard-8`, omit `--performance-monitoring-unit=standard`
and change `--boot-disk-type=pd-balanced`.)*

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
  `ca-certificates`, `python3`, `binutils` (`nm`/`objdump`), `util-linux` (`lscpu`, `taskset`),
  `rsync`.
- Profiling & disassembly tools: `perf` (`linux-tools-common` + `linux-tools-$(uname -r)`),
  `llvm` (`llvm-mca`, `llvm-objdump`), `cargo-show-asm` (`cargo asm`), and persistent sysctl config
  (`/etc/sysctl.d/99-bigbits-perf.conf`) for unprivileged `perf` hardware counter access.
- Latest stable Rust toolchain via `rustup` (with `clippy` and `rustfmt`), verifying `rustc >= 1.91`
  (MSRV in `Cargo.toml`).
- `cargo fetch` to pre-download crate dependencies before timing starts.
- Hardware summary confirming `avx512f` (plus `avx2`, `fma`, `bmi2`, etc.) in `/proc/cpuinfo` and
  probing `perf stat -e cycles,instructions` to verify live vPMU counters.

Flags:
- `--skip-apt` — skip `apt-get` (if packages are already installed)
- `--skip-rustup` — keep the existing Rust installation
- `--skip-perf` — skip `perf`, `llvm`, sysctl setup, and `cargo-show-asm`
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

## 5. Profiling & Optimizing AVX-512 (Hardware Counters & Disassembly)

With `--performance-monitoring-unit=standard` on `c4-standard-8` and `scripts/gcp-setup.sh` run,
you can collect hardware counters and inspect emitted ZMM assembly directly on the VM:

```bash
# Build the Criterion bench binary with debug symbols enabled for profiling
CARGO_TARGET_DIR=target/prof-avx512 \
  CARGO_PROFILE_BENCH_DEBUG=true \
  RUSTFLAGS="-C target-feature=+avx512f -C force-frame-pointers=yes" \
  cargo bench --bench fft --no-run

# Locate the binary and measure hardware counters on a specific benchmark
BENCH_BIN=$(find target/prof-avx512/release/deps -maxdepth 1 -type f -executable -name 'fft-*' | head -n1)
taskset -c 2 perf stat -e cycles,instructions,branches,branch-misses,L1-dcache-load-misses,L1-icache-load-misses \
  "$BENCH_BIN" --bench 'complex_fwd_bwd/bigbits-fft/65536' --profile-time 5

# Sample hotspots with call graphs
taskset -c 2 perf record -F 999 -g --call-graph dwarf \
  "$BENCH_BIN" --bench 'complex_fwd_bwd/bigbits-fft/65536' --profile-time 5
perf report --stdio --no-children | head -n 60

# Inspect emitted AVX-512 assembly for a hot symbol
RUSTFLAGS="-C target-feature=+avx512f" cargo asm --lib --release
```

---

## 6. Collecting Results & Stopping / Deleting the VM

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

To **pause** between optimization sessions (stops CPU billing, keeps disk intact for ~few $/month):

```bash
gcloud compute instances stop bigbits-fft-avx512 --zone=us-central1-a
# Resume later:
gcloud compute instances start bigbits-fft-avx512 --zone=us-central1-a
```

When completely finished, **delete** the VM (and its boot disk) so all billing stops:

```bash
gcloud compute instances delete bigbits-fft-avx512 --zone=us-central1-a
```
