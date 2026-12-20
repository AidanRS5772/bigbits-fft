#!/usr/bin/env bash
# Bootstrap an Ubuntu/Debian GCP VM for AVX-512 testing, benchmarking & profiling of `bigbits-fft`.
#
#   ./scripts/gcp-setup.sh [--skip-apt] [--skip-rustup] [--skip-perf] [--no-fetch]
#
# Installs:
#   - OS build/inspection tools via apt-get (build-essential, pkg-config, git, curl, python3,
#     binutils/nm/objdump, util-linux/lscpu/taskset, rsync)
#   - Profiling & disassembly tools (linux-tools/perf, llvm-mca/llvm-objdump, cargo-show-asm)
#     and persistent sysctl settings for unprivileged `perf` hardware counter profiling
#   - Latest stable Rust toolchain via rustup (MSRV >= 1.91) with clippy & rustfmt
#   - Pre-fetches Cargo dependencies when invoked from a checkout of `bigbits-fft`
#
# Bash 3.2 compatible.
set -euo pipefail

usage() { sed -n '2,14p' "$0" >&2; exit 0; }

SKIP_APT=0
SKIP_RUSTUP=0
SKIP_PERF=0
NO_FETCH=0
while [ $# -gt 0 ]; do
    case "$1" in
        --skip-apt) SKIP_APT=1 ;;
        --skip-rustup) SKIP_RUSTUP=1 ;;
        --skip-perf) SKIP_PERF=1 ;;
        --no-fetch) NO_FETCH=1 ;;
        -h | --help) usage ;;
        *) echo "gcp-setup.sh: unknown option '$1'" >&2; usage ;;
    esac
    shift
done

ROOT=$(cd "$(dirname "$0")/.." && pwd)
log() { printf '[%s] %s\n' "$(date '+%H:%M:%S')" "$*"; }

# 1. System packages
if [ "$SKIP_APT" = 0 ]; then
    if command -v apt-get >/dev/null 2>&1; then
        log "installing OS build and profiling prerequisites via apt-get"
        export DEBIAN_FRONTEND=noninteractive
        sudo apt-get update
        sudo apt-get install -y \
            build-essential \
            pkg-config \
            git \
            curl \
            ca-certificates \
            python3 \
            binutils \
            util-linux \
            rsync
        if [ "$SKIP_PERF" = 0 ]; then
            log "installing perf and LLVM disassembly/analysis tools (llvm-mca, llvm-objdump)"
            KREL=$(uname -r)
            sudo apt-get install -y linux-tools-common llvm || true
            if ! sudo apt-get install -y "linux-tools-${KREL}"; then
                log "warning: linux-tools-${KREL} unavailable; trying linux-tools-gcp / linux-tools-generic"
                sudo apt-get install -y linux-tools-gcp || sudo apt-get install -y linux-tools-generic || true
            fi
        fi
    else
        log "warning: apt-get not found; ensure gcc/cc, nm, lscpu, taskset, git, curl, python3, perf, llvm-mca are installed"
    fi
else
    log "skipping apt-get (--skip-apt)"
fi

# 1b. Persistent sysctl settings for unprivileged `perf` (hardware counters & kernel symbols)
if [ "$SKIP_PERF" = 0 ] && [ "$(uname -s)" = "Linux" ] && command -v sudo >/dev/null 2>&1; then
    log "configuring sysctl for unprivileged perf profiling (/etc/sysctl.d/99-bigbits-perf.conf)"
    sudo tee /etc/sysctl.d/99-bigbits-perf.conf >/dev/null <<'SYSCTL'
# Allow unprivileged `perf stat` and `perf record` on GCP VMs with vPMU enabled.
kernel.perf_event_paranoid = -1
kernel.kptr_restrict = 0
SYSCTL
    sudo sysctl --system >/dev/null 2>&1 || {
        sudo sysctl -w kernel.perf_event_paranoid=-1 >/dev/null 2>&1 || true
        sudo sysctl -w kernel.kptr_restrict=0 >/dev/null 2>&1 || true
    }
fi

# 2. Rust toolchain via rustup (apt's rustc is far older than MSRV 1.91)
if [ -f "$HOME/.cargo/env" ]; then
    # shellcheck source=/dev/null
    . "$HOME/.cargo/env"
fi

if [ "$SKIP_RUSTUP" = 0 ]; then
    if ! command -v rustup >/dev/null 2>&1; then
        log "installing rustup (stable toolchain)"
        curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable
        # shellcheck source=/dev/null
        . "$HOME/.cargo/env"
    else
        log "updating rustup stable toolchain"
        rustup update stable
        rustup default stable
    fi
    rustup component add clippy rustfmt
else
    log "skipping rustup (--skip-rustup)"
fi

if ! command -v rustc >/dev/null 2>&1; then
    echo "error: rustc not found on PATH; run without --skip-rustup or source ~/.cargo/env" >&2
    exit 1
fi

# Verify MSRV >= 1.91
RUSTC_VER=$(rustc -V)
log "toolchain: $RUSTC_VER"
python3 - "$RUSTC_VER" <<'PY'
import re, sys
ver = sys.argv[1]
m = re.search(r'(\d+)\.(\d+)', ver)
if not m:
    sys.exit(f"could not parse rustc version: {ver}")
maj, minor = int(m.group(1)), int(m.group(2))
if (maj, minor) < (1, 91):
    sys.exit(f"bigbits-fft requires Rust >= 1.91 (found {maj}.{minor})")
PY

# 3. Pre-fetch crate dependencies and install cargo-show-asm for AVX-512 disassembly
if [ "$NO_FETCH" = 0 ] && [ -f "$ROOT/Cargo.toml" ]; then
    log "pre-fetching Cargo dependencies in $ROOT"
    (cd "$ROOT" && cargo fetch)
fi

if [ "$SKIP_PERF" = 0 ] && ! command -v cargo-asm >/dev/null 2>&1; then
    log "installing cargo-show-asm (for inspecting emitted ZMM/AVX-512 assembly)"
    cargo install --locked cargo-show-asm || log "warning: cargo-show-asm install failed (continuing)"
fi

# 4. Environment & AVX-512 readiness report
log "=== Environment Summary ==="
uname -srm
if [ -r /proc/cpuinfo ]; then
    MODEL=$(grep -m1 'model name' /proc/cpuinfo | sed 's/.*: //' || true)
    FLAGS=$(grep -m1 '^flags' /proc/cpuinfo | tr ' ' '\n' | grep -E '^(avx|avx2|fma|f16c|bmi2|avx512f|avx512dq|avx512vl|avx512bw|avx512vbmi|avx512vbmi2)$' | sort -u | tr '\n' ' ' || true)
    echo "CPU model : ${MODEL:-unknown}"
    echo "vCPUs     : $(nproc 2>/dev/null || echo unknown)"
    echo "SIMD flags: ${FLAGS:-none}"
    if ! printf '%s\n' "$FLAGS" | grep -qw avx512f; then
        echo "WARNING   : avx512f NOT detected in /proc/cpuinfo! Check your GCP machine type / --min-cpu-platform." >&2
    fi
fi
free -h 2>/dev/null | head -n 2 || true
df -h "$ROOT" 2>/dev/null || true
echo "rustc     : $(rustc -V)"
echo "cargo     : $(cargo -V)"
if command -v perf >/dev/null 2>&1; then
    echo "perf      : $(perf --version 2>/dev/null || echo available)"
    PERF_OUT=$(perf stat -e cycles,instructions -- true 2>&1 || true)
    if printf '%s\n' "$PERF_OUT" | grep -q '<not supported>'; then
        echo "vPMU      : hardware counters NOT exposed (create a c4 VM with --performance-monitoring-unit=standard)"
    elif printf '%s\n' "$PERF_OUT" | grep -q 'instructions'; then
        echo "vPMU      : hardware counters active (cycles, instructions)"
    else
        echo "vPMU      : perf probe inconclusive (check kernel.perf_event_paranoid)"
    fi
else
    echo "perf      : not installed"
fi
echo "llvm-mca  : $(command -v llvm-mca 2>/dev/null || echo 'not installed')"
echo "cargo-asm : $(command -v cargo-asm 2>/dev/null || echo 'not installed')"

cat <<'EOF'

Setup complete. If `cargo` is not yet in your current shell PATH, run:
    source "$HOME/.cargo/env"

Next steps:
    ./scripts/avx512-bench.sh --quick   # fast smoke test (~2-4 min)
    ./scripts/avx512-bench.sh           # full AVX-512 correctness + benchmark collection
EOF
