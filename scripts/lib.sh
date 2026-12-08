# Shared helpers for scripts/gate.sh, scripts/ab-bench.sh and scripts/x86-gate.sh.
# Sourced, not run. Bash 3.2 compatible (macOS /bin/bash): no associative arrays, no mapfile.

# Repository root of the checkout the sourcing script lives in.
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)

# A benchmark run holds this directory (created atomically with mkdir) for its whole duration, so
# a gate run never loads the machine while numbers are being taken. Its `pid` file names the owner.
BENCH_LOCK=${BENCH_LOCK:-/tmp/bigbits-fft-bench.lock}
# Each running gate drops a `<prefix><pid>` marker; a benchmark waits for live ones before measuring.
GATE_MARK_PREFIX=${GATE_MARK_PREFIX:-/tmp/bigbits-fft-gate.}

log() { printf '%s\n' "[$(date '+%H:%M:%S')] $*" >&2; }

# Removes the bench lock if its recorded owner is no longer alive (or it has had no owner for 30 s).
# The lock is first renamed atomically to a private name, so two waiters can never both remove it
# and one of them then delete a lock that a third process has just taken. Returns 0 if it removed it.
clear_stale_bench_lock() {
    local owner age now mtime grave
    owner=$(cat "$BENCH_LOCK/pid" 2>/dev/null || true)
    if [ -n "$owner" ]; then
        kill -0 "$owner" 2>/dev/null && return 1
    else
        now=$(date +%s)
        mtime=$(stat -f %m "$BENCH_LOCK" 2>/dev/null || stat -c %Y "$BENCH_LOCK" 2>/dev/null || echo "$now")
        age=$((now - mtime))
        [ "$age" -lt 30 ] && return 1
    fi
    grave="$BENCH_LOCK.stale.$$"
    mv "$BENCH_LOCK" "$grave" 2>/dev/null || return 1
    # Another process may have replaced the stale lock with a live one between our check and the mv.
    owner=$(cat "$grave/pid" 2>/dev/null || true)
    if [ -n "$owner" ] && kill -0 "$owner" 2>/dev/null; then
        mv "$grave" "$BENCH_LOCK" 2>/dev/null || true
        return 1
    fi
    log "removing stale bench lock $BENCH_LOCK (owner pid ${owner:-none} is gone)"
    rm -rf "$grave"
    return 0
}

# Blocks while a benchmark holds the lock (polls every 10 s).
wait_for_bench_lock() {
    local said=0
    while [ -d "$BENCH_LOCK" ]; do
        clear_stale_bench_lock && continue
        if [ "$said" = 0 ]; then
            log "waiting for the benchmark lock $BENCH_LOCK (owner pid $(cat "$BENCH_LOCK/pid" 2>/dev/null || echo '?'))"
            said=1
        fi
        sleep 10
    done
}

# Takes the bench lock (waiting for any other holder) and releases it when this shell exits.
acquire_bench_lock() {
    local said=0
    while ! mkdir "$BENCH_LOCK" 2>/dev/null; do
        clear_stale_bench_lock && continue
        if [ "$said" = 0 ]; then
            log "waiting for the benchmark lock $BENCH_LOCK (owner pid $(cat "$BENCH_LOCK/pid" 2>/dev/null || echo '?'))"
            said=1
        fi
        sleep 10
    done
    echo $$ >"$BENCH_LOCK/pid"
    BENCH_LOCK_HELD=1
}

release_bench_lock() {
    if [ "${BENCH_LOCK_HELD:-0}" = 1 ] && [ "$(cat "$BENCH_LOCK/pid" 2>/dev/null || true)" = "$$" ]; then
        rm -rf "$BENCH_LOCK"
    fi
    BENCH_LOCK_HELD=0
}

# Blocks while any gate run that is still alive has its marker down (polls every 10 s).
wait_for_gates() {
    local said=0 busy f pid
    while :; do
        busy=0
        for f in "$GATE_MARK_PREFIX"*; do
            [ -e "$f" ] || continue
            pid=${f#"$GATE_MARK_PREFIX"}
            if kill -0 "$pid" 2>/dev/null; then busy=1; else rm -f "$f"; fi
        done
        [ "$busy" = 0 ] && return 0
        if [ "$said" = 0 ]; then log "waiting for running gate.sh to finish before measuring"; said=1; fi
        sleep 10
    done
}

# Prints the full commit hash of a ref, or fails.
resolve_ref() {
    git -C "$ROOT" rev-parse --verify --quiet "$1^{commit}" || { log "error: unknown ref '$1'"; return 1; }
}

# Ensures a detached worktree of commit $1 at $ROOT/target/ab/<short sha> and prints its path.
# Reuses a valid one. Copies the main checkout's Cargo.lock (git-ignored) so every ref builds against
# the same dependency versions.
ensure_worktree() {
    local sha=$1 short dir
    short=${sha:0:12}
    dir="$ROOT/target/ab/$short"
    if [ -f "$dir/.git" ] && [ "$(git -C "$dir" rev-parse HEAD 2>/dev/null || true)" = "$sha" ] \
        && [ -z "$(git -C "$dir" status --porcelain --untracked-files=no 2>/dev/null || echo dirty)" ]; then
        log "reusing worktree $dir"
    else
        if [ -e "$dir" ]; then
            log "replacing stale worktree $dir"
            git -C "$ROOT" worktree remove --force "$dir" >/dev/null 2>&1 || rm -rf "$dir"
        fi
        git -C "$ROOT" worktree prune
        mkdir -p "$ROOT/target/ab"
        git -C "$ROOT" worktree add --detach "$dir" "$sha" >&2
    fi
    if [ -f "$ROOT/Cargo.lock" ] && ! git -C "$dir" ls-files --error-unmatch Cargo.lock >/dev/null 2>&1; then
        cp "$ROOT/Cargo.lock" "$dir/Cargo.lock"
    fi
    printf '%s\n' "$dir"
}
