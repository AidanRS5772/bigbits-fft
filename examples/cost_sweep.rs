//! Measures `Product`'s plan cost table (`src/bound.rs`, "Product plan cost") on the machine it runs
//! on, re-times every move a table makes, and checks the chunk model ("Chunked lopsided products")
//! against it. `scripts/x86-cost.sh` runs it on x86-64. Build it as the benches are built (thin LTO,
//! one codegen unit), or the table measures a different build:
//!
//! ```text
//! CARGO_PROFILE_RELEASE_LTO=thin CARGO_PROFILE_RELEASE_CODEGEN_UNITS=1 CARGO_TARGET_DIR=target/cost \
//!     cargo run --release --example cost_sweep -- COMMAND [options]
//!
//! table [--out FILE]      sweep, then verify with --fix; prints (or writes) the table, ready to
//!                         paste into bound.rs
//! sweep                   the measured table only
//! verify [--table FILE] [--fix]
//!                         re-time each move of a table (default: the one this process plans on),
//!                         base vs candidate; exit 2 unless every move is confirmed
//! chunks [--table FILE]   the chunk model on a table (on, whatever bound.rs says) against the
//!                         measured whole and chunked products, at the shapes it was calibrated on
//! compare FILE [FILE2]    two tables' entries and moves (FILE2 default: the one this process plans on)
//! moves [--table FILE]    a table's moves, untimed
//! backend                 the table this process plans on (`NEON_FCMA_COST`, `AVX2_FMA_COST` or none)
//!
//! options: --lo N (8) --hi N (1048576) limbs; --sweeps S (2) of --rounds R (5) each;
//!          --batch-ms T (8) per timed batch; --verify-rounds R (7); --name NAME (the backend's)
//! ```
//!
//! A table entry is the `Product::mul` time on the size `odd * 2^twos` limbs in hundredths of a
//! nanosecond per limb, for a guaranteed pair filling it (`len_a` half the size, or the largest
//! power-of-two fraction of that the size guarantees), on a plan forced onto that size
//! (`dev::product_forced`, which never chunks): the least of the sweeps' minima. Each sweep runs
//! its rounds over every size in turn (alternating direction), so drift spreads over all sizes.
//!
//! Verification finds every move the table makes (a pair's least size `L` to a faster size `C` of
//! its tier): every limb sum up to the largest measured size, cut by `CostPlanner::splits` into
//! runs of `len_a` that plan alike, one pair a run, so none is missed. It takes the most balanced
//! pair making each move and times `mul` (and `sqr` of its shorter length) on `L` against `C`,
//! interleaved ABBA. A move is confirmed when `C` is faster at both by half the table's own margin
//! (`MARGIN_PCT / 2`), so noise does not confirm a move that is really slower. `--fix` drops each
//! rejected move by zeroing one entry, which keeps every pair it moved on its least size, and
//! repeats until every move left is confirmed (moves the change creates are timed too). The entry
//! zeroed is `C`'s where `L` has other confirmed moves and `C` is no confirmed move's target, else
//! `L`'s. Either way a zeroed size is neither moved from nor moved to, and drops out of the chunk
//! model's sizes: conservative (those pairs run as without a table), at the price of moves the
//! entry would have made and were not rejected.

use bigbits_fft::dev::{product_forced, CostPlanner, ProductCostTable, FFT_ODD_PARTS};
use bigbits_fft::{FftError, Product, Tuning};
use std::collections::BTreeMap;
use std::hint::black_box;
use std::time::Instant;

const TWOS: usize = ProductCostTable::TWOS;

struct Opts {
    lo: usize,
    hi: usize,
    sweeps: usize,
    rounds: usize,
    batch_ns: f64,
    verify_rounds: usize,
    threads: usize,
    name: Option<String>,
    out: Option<String>,
    table: Option<String>,
    fix: bool,
    files: Vec<String>,
}

fn usage() -> ! {
    eprintln!("usage: cost_sweep table|sweep|verify|chunks|compare|moves|backend [options] (see examples/cost_sweep.rs)");
    std::process::exit(64)
}

fn parse_opts(args: &[String]) -> Opts {
    let mut o = Opts {
        lo: 8,
        hi: 1 << 20,
        sweeps: 2,
        rounds: 5,
        batch_ns: 8e6,
        verify_rounds: 7,
        threads: 1,
        name: None,
        out: None,
        table: None,
        fix: false,
        files: Vec::new(),
    };
    let mut i = 0;
    while i < args.len() {
        let value = |i: usize| args.get(i + 1).cloned().unwrap_or_else(|| usage());
        let number = |i: usize| value(i).replace('_', "").parse::<usize>().unwrap_or_else(|_| usage());
        match args[i].as_str() {
            "--lo" => o.lo = number(i),
            "--hi" => o.hi = number(i),
            "--sweeps" => o.sweeps = number(i).max(1),
            "--rounds" => o.rounds = number(i).max(1),
            "--batch-ms" => o.batch_ns = value(i).parse::<f64>().unwrap_or_else(|_| usage()) * 1e6,
            "--verify-rounds" => o.verify_rounds = number(i).max(1),
            "--threads" => o.threads = number(i).max(1),
            "--name" => o.name = Some(value(i)),
            "--out" => o.out = Some(value(i)),
            "--table" => o.table = Some(value(i)),
            "--fix" => {
                o.fix = true;
                i += 1;
                continue;
            }
            other if !other.starts_with("--") => {
                o.files.push(other.to_string());
                i += 1;
                continue;
            }
            _ => usage(),
        }
        i += 2;
    }
    o
}

fn read_table(path: &str) -> ProductCostTable {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    ProductCostTable::parse(&text).unwrap_or_else(|e| panic!("{path}: {e}"))
}

// Pseudo-random limbs with a nonzero top limb.
fn limbs(n: usize, seed: u64) -> Vec<u64> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut v: Vec<u64> = (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        })
        .collect();
    if let Some(top) = v.last_mut() {
        *top |= 1 << 63;
    }
    v
}

// One timed product: a plan forced onto `digits` (whole, or in `chunks`), its operands and buffers.
struct Case {
    plan: Product<'static>,
    a: Vec<u64>,
    b: Option<Vec<u64>>,
    out: Vec<u64>,
    scratch: Vec<u64>,
}

impl Case {
    // `mul` of `len_a` by `len_b`, or `sqr` of `len_a` when `len_b` is `None`, whole on `digits`.
    fn new(len_a: usize, len_b: Option<usize>, digits: usize) -> Result<Case, FftError> {
        Case::chunked(len_a, len_b, digits, None)
    }

    // As `new`, a `mul` in `chunks` (`(chunk_digits, c)`) when given.
    fn chunked(len_a: usize, len_b: Option<usize>, digits: usize, chunks: Option<(usize, usize)>) -> Result<Case, FftError> {
        Case::chunked_with(len_a, len_b, digits, chunks, &Tuning::default())
    }

    fn chunked_with(
        len_a: usize,
        len_b: Option<usize>,
        digits: usize,
        chunks: Option<(usize, usize)>,
        tuning: &Tuning,
    ) -> Result<Case, FftError> {
        let plan = product_forced(len_a, len_b.unwrap_or(len_a), digits, chunks, tuning)?;
        let out = vec![0u64; len_a + len_b.unwrap_or(len_a)];
        let scratch = vec![0u64; plan.scratch_len()];
        Ok(Case { plan, a: limbs(len_a, 1), b: len_b.map(|lb| limbs(lb, 2)), out, scratch })
    }

    fn run(&mut self) -> u64 {
        let done = match &self.b {
            Some(b) => self.plan.mul(&self.a, b, &mut self.out, &mut self.scratch),
            None => self.plan.sqr(&self.a, &mut self.out, &mut self.scratch),
        };
        done.expect("random operands prove their products")
    }

    // Nanoseconds per call over a batch of about `target_ns` (at least 3 calls), after 2 warm-up calls.
    fn time(&mut self, target_ns: f64) -> f64 {
        let start = Instant::now();
        black_box(self.run());
        black_box(self.run());
        let one = start.elapsed().as_nanos() as f64 / 2.0;
        let reps = ((target_ns / one.max(1.0)).ceil() as usize).clamp(3, 100_000);
        let start = Instant::now();
        for _ in 0..reps {
            black_box(self.run());
        }
        start.elapsed().as_nanos() as f64 / reps as f64
    }
}

fn size_of(part: usize, twos: usize) -> usize {
    FFT_ODD_PARTS[part] << twos
}

fn describe(size: usize) -> String {
    let twos = size.trailing_zeros();
    format!("{} * 2^{twos}", size >> twos)
}

// Every size with a table entry in `[lo, hi]`: `(part, twos, size)`, ascending.
fn sizes(lo: usize, hi: usize) -> Vec<(usize, usize, usize)> {
    let mut all: Vec<(usize, usize, usize)> = (0..FFT_ODD_PARTS.len())
        .flat_map(|part| (0..TWOS).map(move |twos| (part, twos, size_of(part, twos))))
        .filter(|&(_, _, size)| size >= lo.max(2) && size <= hi)
        .collect();
    all.sort_by_key(|&(_, _, size)| size);
    all
}

// The pair an entry is timed on: `len_a` half the size or the largest power-of-two fraction of it
// that the size guarantees, `len_b` the rest.
fn entry_pair(size: usize) -> (usize, usize) {
    let probe = product_forced(1, 1, 4 * size, None, &Tuning::default()).expect("a product size");
    let mut la = size / 2;
    while la > 1 && !probe.guarantees(la, size - la) {
        la /= 2;
    }
    assert!(probe.guarantees(la, size - la), "no guaranteed pair fills {size}");
    (la, size - la)
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    if v.is_empty() { 0.0 } else { v[v.len() / 2] }
}

// The measured table: each sweep's minimum per size, the least of them as the entry; and how far
// apart the sweeps' minima are (median, worst), as fractions.
fn sweep(o: &Opts) -> (ProductCostTable, f64, f64) {
    let sizes = sizes(o.lo, o.hi);
    let pairs: Vec<(usize, usize)> = sizes.iter().map(|&(_, _, size)| entry_pair(size)).collect();
    let mut minima = vec![vec![f64::INFINITY; sizes.len()]; o.sweeps];
    let started = Instant::now();
    for (s, mins) in minima.iter_mut().enumerate() {
        for round in 0..o.rounds {
            let order: Vec<usize> = if round % 2 == 0 { (0..sizes.len()).collect() } else { (0..sizes.len()).rev().collect() };
            for i in order {
                let (la, lb) = pairs[i];
                let mut case = Case::new(la, Some(lb), 4 * sizes[i].2).expect("a guaranteed pair");
                mins[i] = mins[i].min(case.time(o.batch_ns));
            }
            eprintln!("sweep {}/{}, round {}/{} done ({:.0} s)", s + 1, o.sweeps, round + 1, o.rounds, started.elapsed().as_secs_f64());
        }
    }
    let mut table = [[0u16; TWOS]; FFT_ODD_PARTS.len()];
    let mut spread = Vec::new();
    for (i, &(part, twos, size)) in sizes.iter().enumerate() {
        let least = minima.iter().map(|m| m[i]).fold(f64::INFINITY, f64::min);
        let most = minima.iter().map(|m| m[i]).fold(0.0, f64::max);
        spread.push(most / least - 1.0);
        table[part][twos] = (least / size as f64 * 100.0).round().clamp(1.0, u16::MAX as f64) as u16;
    }
    let worst = spread.iter().copied().fold(0.0, f64::max);
    (ProductCostTable(table), median(&mut spread), worst)
}

// A move a table makes: pairs whose least size is `from` digits plan on `to`; `pair` the most
// balanced one found (then the longest).
#[derive(Clone, Copy, Debug)]
struct Move {
    from: usize,
    to: usize,
    pair: (usize, usize),
}

// Every move `table` makes: every limb sum to the largest size with a cost (no pair past it has a
// least size with one), each cut into the runs of `len_a` that plan alike (`CostPlanner::splits`),
// the last (most balanced) pair of each run planned least and on the table. Threads take every
// `threads`-th sum.
fn moves(table: &ProductCostTable) -> Vec<Move> {
    let planner = table.planner();
    let top = sizes(2, usize::MAX).into_iter().filter(|&(part, twos, _)| table.0[part][twos] != 0).map(|(_, _, size)| size).max().unwrap_or(0);
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let parts: Vec<Vec<Move>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads)
            .map(|t| {
                let planner = &planner;
                scope.spawn(move || {
                    let mut local: BTreeMap<(usize, usize), Move> = BTreeMap::new();
                    for limbs in (2 + t..=top).step_by(threads) {
                        let splits = CostPlanner::splits(limbs);
                        for (i, _) in splits.iter().enumerate() {
                            let la = splits.get(i + 1).map_or(limbs / 2, |next| next - 1);
                            let lb = limbs - la;
                            let (Some(from), Some(to)) = (CostPlanner::least_digits(la, lb), planner.digits(la, lb)) else { continue };
                            if from != to {
                                keep(&mut local, Move { from, to, pair: (la, lb) });
                            }
                        }
                    }
                    local.into_values().collect()
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().expect("a move search thread")).collect()
    });
    let mut found = BTreeMap::new();
    parts.into_iter().flatten().for_each(|m| keep(&mut found, m));
    found.into_values().collect()
}

// Adds `m` to `found`, keeping per move the most balanced pair (then the longest).
fn keep(found: &mut BTreeMap<(usize, usize), Move>, m: Move) {
    let entry = found.entry((m.from, m.to)).or_insert(m);
    let ((la, lb), (ea, eb)) = (m.pair, entry.pair);
    if (la.min(lb), la + lb) > (ea.min(eb), ea + eb) {
        entry.pair = m.pair;
    }
}

struct Verdict {
    mul: (f64, f64),
    sqr: Option<(f64, f64)>,
}

// A candidate must beat the base by this fraction to confirm a move: half the table's margin.
const CONFIRM: f64 = ProductCostTable::MARGIN_PCT as f64 / 200.0;

impl Verdict {
    fn confirmed(&self) -> bool {
        let faster = |(base, cand): (f64, f64)| cand < base * (1.0 - CONFIRM);
        faster(self.mul) && self.sqr.is_none_or(faster)
    }
}

// Times `m.pair` on the least size against the move's, interleaved ABBA, `rounds` times: the minima.
fn retime(m: &Move, o: &Opts) -> Verdict {
    let (la, lb) = m.pair;
    let n = la.min(lb);
    let mut mul = [Case::new(la, Some(lb), m.from).unwrap(), Case::new(la, Some(lb), m.to).unwrap()];
    let mut sqr = match (Case::new(n, None, m.from), Case::new(n, None, m.to)) {
        (Ok(base), Ok(cand)) => Some([base, cand]),
        _ => None,
    };
    let mut best = [[f64::INFINITY; 2]; 2];
    for round in 0..o.verify_rounds {
        let order = if round % 2 == 0 { [0, 1] } else { [1, 0] };
        for side in order {
            best[0][side] = best[0][side].min(mul[side].time(o.batch_ns));
            if let Some(sqr) = sqr.as_mut() {
                best[1][side] = best[1][side].min(sqr[side].time(o.batch_ns));
            }
        }
    }
    Verdict { mul: (best[0][0], best[0][1]), sqr: sqr.map(|_| (best[1][0], best[1][1])) }
}

fn percent(base: f64, cand: f64) -> String {
    format!("{:+.1}%", 100.0 * (cand / base - 1.0))
}

fn report(m: &Move, v: &Verdict) -> String {
    let (la, lb) = m.pair;
    let sqr = match v.sqr {
        Some((base, cand)) => format!(", sqr {} {base:.0} -> {cand:.0} ns ({})", la.min(lb), percent(base, cand)),
        None => String::new(),
    };
    format!(
        "{} -> {} limbs ({} -> {}) at {la} x {lb}: mul {:.0} -> {:.0} ns ({}){sqr}: {}",
        m.from / 4,
        m.to / 4,
        describe(m.from / 4),
        describe(m.to / 4),
        v.mul.0,
        v.mul.1,
        percent(v.mul.0, v.mul.1),
        if v.confirmed() { "confirmed" } else { "REJECTED" }
    )
}

fn entry_of(size: usize) -> (usize, usize) {
    let twos = size.trailing_zeros() as usize;
    (FFT_ODD_PARTS.iter().position(|&odd| odd == size >> twos).unwrap(), twos)
}

// Re-times every move of `table`; with `fix`, drops each rejected move by zeroing one entry (the
// module docs) and repeats until every move left is confirmed. The final table, the report lines
// and whether every move left is confirmed.
fn verify(mut table: ProductCostTable, o: &Opts, fix: bool) -> (ProductCostTable, Vec<String>, bool) {
    let mut done: BTreeMap<(usize, usize), (String, bool)> = BTreeMap::new();
    let mut dropped = Vec::new();
    loop {
        let found = moves(&table);
        eprintln!("verifying {} moves ({} timed before)", found.len(), found.iter().filter(|m| done.contains_key(&(m.from, m.to))).count());
        for m in &found {
            if done.contains_key(&(m.from, m.to)) {
                continue;
            }
            let v = retime(m, o);
            let line = report(m, &v);
            eprintln!("  {line}");
            done.insert((m.from, m.to), (line, v.confirmed()));
        }
        let confirmed = |m: &&Move| done[&(m.from, m.to)].1;
        let rejected: Vec<Move> = found.iter().filter(|m| !confirmed(m)).copied().collect();
        if rejected.is_empty() || !fix {
            let mut lines: Vec<String> = found.iter().map(|m| done[&(m.from, m.to)].0.clone()).collect();
            lines.extend(dropped);
            return (table, lines, rejected.is_empty());
        }
        let kept: Vec<Move> = found.iter().filter(confirmed).copied().collect();
        for m in rejected {
            let from_moves = kept.iter().any(|k| k.from == m.from);
            let to_target = kept.iter().any(|k| k.to == m.to);
            let zero = if from_moves && !to_target { m.to / 4 } else { m.from / 4 };
            let (part, twos) = entry_of(zero);
            if table.0[part][twos] != 0 {
                table.0[part][twos] = 0;
                dropped.push(format!("dropped: entry {} ({zero} limbs) zeroed ({} -> {} limbs rejected)", describe(zero), m.from / 4, m.to / 4));
            }
        }
    }
}

// The cost of `size` limbs on `table`, in hundredths of a nanosecond (0: unknown).
fn cost_of(table: &ProductCostTable, size: usize) -> f64 {
    let (part, twos) = entry_of(size);
    table.0[part].get(twos).map_or(0.0, |&e| e as f64 * size as f64)
}

// The chunk model on `table` (on, whatever `bound.rs` says) at the shapes it was calibrated on, and
// lopsided ones around them: per shape the model's chunks, its predicted `whole / chunked` time and
// the measured one (ABBA minima of `mul`, whole against chunked, on the plan's own size). The report
// lines and whether the model holds: every shape it chunks measured faster by `CHUNK_MARGIN_PCT / 2`
// percent, and its prediction no more than `CHUNK_MARGIN_PCT` percent above the measured.
fn chunk_check(table: &ProductCostTable, o: &Opts) -> (Vec<String>, bool) {
    let planner = table.planner();
    let tuning = Tuning::preset(o.threads);
    let margin = ProductCostTable::CHUNK_MARGIN_PCT as f64 / 100.0;
    let shapes = [
        (100, 800), (64, 960), (100, 10_000), (256, 16_384), (1000, 8000), (1000, 15_000), (1, 100_000),
        (500, 2600), (2048, 30_720), (40, 200_000), (3000, 60_000), (12, 1500),
    ];
    let (mut lines, mut holds, mut worst) = (Vec::new(), true, 0.0f64);
    for (la, lb) in shapes.into_iter().filter(|&(la, lb)| la + lb <= o.hi) {
        let Some(digits) = planner.digits(la, lb) else { continue };
        let Some((chunk_digits, c)) = planner.chunks_with(la, lb, digits, &tuning) else {
            lines.push(format!("{la} x {lb} on {} limbs ({}t): whole (the model does not chunk it)", digits / 4, o.threads));
            continue;
        };
        let n = lb.div_ceil(c);
        let predicted = cost_of(table, digits / 4) / (cost_of(table, chunk_digits / 4) * (1 + 3 * n) as f64 / 4.0);
        let mut cases = [
            Case::chunked_with(la, Some(lb), digits, None, &tuning).unwrap(),
            Case::chunked_with(la, Some(lb), digits, Some((chunk_digits, c)), &tuning).unwrap(),
        ];
        let mut best = [f64::INFINITY; 2];
        for round in 0..o.verify_rounds {
            for side in if round % 2 == 0 { [0, 1] } else { [1, 0] } {
                best[side] = best[side].min(cases[side].time(o.batch_ns));
            }
        }
        let measured = best[0] / best[1];
        let optimism = predicted / measured - 1.0;
        let ok = if o.threads == 1 {
            measured > 1.0 + margin / 2.0 && optimism <= margin
        } else {
            measured > 1.0 + margin / 2.0
        };
        holds &= ok;
        worst = worst.max(optimism);
        let line = format!(
            "{la} x {lb} on {} limbs ({}t): {n} chunks of {c} on {} limbs; whole / chunked predicted_1t {predicted:.2}, measured {measured:.2} ({:.0} -> {:.0} ns), model {:+.1}%{}",
            digits / 4,
            o.threads,
            chunk_digits / 4,
            best[0],
            best[1],
            100.0 * optimism,
            if ok { "" } else { ": FAILS" }
        );
        eprintln!("  {line}");
        lines.push(line);
    }
    lines.push(format!(
        "chunk model {}: worst optimism {:+.1}% (CHUNK_MARGIN_PCT {}%){}",
        if holds { "holds" } else { "does NOT hold" },
        100.0 * worst,
        ProductCostTable::CHUNK_MARGIN_PCT,
        if holds { "; it may be turned on for this table (ProductCosts::new(.., true))" } else { "; keep it off for this table" }
    ));
    (lines, holds)
}

fn active() -> (ProductCostTable, Option<&'static str>) {
    ProductCostTable::active()
}

fn table_name(o: &Opts) -> String {
    o.name.clone().or_else(|| active().1.map(str::to_string)).unwrap_or_else(|| "PRODUCT_COST".to_string())
}

fn emit(o: &Opts, text: &str) {
    match &o.out {
        Some(path) => {
            std::fs::write(path, text).unwrap_or_else(|e| panic!("{path}: {e}"));
            eprintln!("wrote {path}");
        }
        None => print!("{text}"),
    }
}

fn header(o: &Opts) -> String {
    let (_, name) = active();
    let mut text = format!(
        "// Measured by examples/cost_sweep.rs: {} f64 lanes, plans on {}; sizes {} to {} limbs.\n",
        bigbits_fft::dev::fft_lanes(),
        name.unwrap_or("no table (every plan the least size)"),
        o.lo,
        o.hi
    );
    if name.is_none() {
        text.push_str("// WARNING: this backend has no table slot in bound.rs; the table would not be used.\n");
    }
    if ProductCostTable::chunks_active() {
        text.push_str("// The chunk model is on for this backend's table.\n");
    }
    text
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(command) = args.first() else { usage() };
    let o = parse_opts(&args[1..]);
    match command.as_str() {
        "sweep" | "table" => {
            let (measured, med, worst) = sweep(&o);
            let mut text = header(&o);
            text.push_str(&format!(
                "// {} sweeps of {} rounds, {} ms batches: sweeps agree within {:.1}% (median) and {:.1}% (worst).\n",
                o.sweeps,
                o.rounds,
                o.batch_ns / 1e6,
                100.0 * med,
                100.0 * worst
            ));
            let table = if command == "table" {
                let (fixed, lines, ok) = verify(measured, &o, true);
                text.push_str(&format!("// Moves ({} rounds, ABBA, base -> candidate):\n", o.verify_rounds));
                lines.iter().for_each(|l| text.push_str(&format!("//   {l}\n")));
                if !ok {
                    text.push_str("// WARNING: not every move is confirmed.\n");
                }
                if fixed != measured {
                    text.push_str("// As measured, before dropping rejected moves:\n");
                    measured.to_rust(&table_name(&o)).lines().for_each(|l| text.push_str(&format!("// {l}\n")));
                }
                fixed
            } else {
                measured
            };
            text.push_str(&table.to_rust(&table_name(&o)));
            emit(&o, &text);
        }
        "verify" => {
            let table = o.table.as_deref().map_or_else(|| active().0, read_table);
            let (fixed, lines, ok) = verify(table, &o, o.fix);
            let mut text = header(&o);
            lines.iter().for_each(|l| text.push_str(&format!("//   {l}\n")));
            if o.fix {
                text.push_str(&fixed.to_rust(&table_name(&o)));
            }
            emit(&o, &text);
            if !ok {
                std::process::exit(2);
            }
        }
        "chunks" => {
            let table = o.table.as_deref().map_or_else(|| active().0, read_table);
            let (lines, holds) = chunk_check(&table, &o);
            let mut text = header(&o);
            text.push_str(&format!("// Chunk model ({} rounds, ABBA, whole vs chunked mul):\n", o.verify_rounds));
            lines.iter().for_each(|l| text.push_str(&format!("//   {l}\n")));
            emit(&o, &text);
            if !holds {
                std::process::exit(2);
            }
        }
        "backend" => println!("{} ({} f64 lanes)", active().1.unwrap_or("none"), bigbits_fft::dev::fft_lanes()),
        "moves" => {
            let table = o.table.as_deref().map_or_else(|| active().0, read_table);
            for m in moves(&table) {
                println!("{} -> {} limbs ({} -> {}), e.g. {} x {}", m.from / 4, m.to / 4, describe(m.from / 4), describe(m.to / 4), m.pair.0, m.pair.1);
            }
        }
        "compare" => {
            let a = read_table(o.files.first().unwrap_or_else(|| usage()));
            let b = o.files.get(1).map_or_else(|| active().0, |path| read_table(path));
            let mut ratios: Vec<f64> = Vec::new();
            for (ra, rb) in a.0.iter().zip(&b.0) {
                for (&x, &y) in ra.iter().zip(rb) {
                    if x != 0 && y != 0 {
                        ratios.push(x as f64 / y as f64 - 1.0);
                    }
                }
            }
            let mut abs: Vec<f64> = ratios.iter().map(|r| r.abs()).collect();
            let worst = abs.iter().copied().fold(0.0, f64::max);
            println!("{} entries in both: first / second - 1 median {:+.2}%, |.| median {:.2}%, worst {:.2}%", ratios.len(), 100.0 * median(&mut ratios.clone()), 100.0 * median(&mut abs), 100.0 * worst);
            let key = |m: &Move| (m.from, m.to);
            let (ma, mb) = (moves(&a), moves(&b));
            let (ka, kb): (Vec<_>, Vec<_>) = (ma.iter().map(key).collect(), mb.iter().map(key).collect());
            println!("moves: {} in the first, {} in the second, {} in both", ka.len(), kb.len(), ka.iter().filter(|k| kb.contains(k)).count());
            for m in ma.iter().filter(|m| !kb.contains(&key(m))) {
                println!("  first only:  {} -> {} limbs ({} -> {})", m.from / 4, m.to / 4, describe(m.from / 4), describe(m.to / 4));
            }
            for m in mb.iter().filter(|m| !ka.contains(&key(m))) {
                println!("  second only: {} -> {} limbs ({} -> {})", m.from / 4, m.to / 4, describe(m.from / 4), describe(m.to / 4));
            }
        }
        _ => usage(),
    }
}
