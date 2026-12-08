"""Helpers for scripts/ab-bench.sh. Run with `python3 -I` (standard library only).

  ab_report.py exe <cargo-json-file>
      Prints the bench executable path from `cargo bench --no-run --message-format=json` output.

  ab_report.py report --home DIR --a A0,A1,... --b B1,... --out FILE [--title TEXT]
      Reads every benchmark's median from $CRITERION_HOME/<bench id>/<tag>/estimates.json and prints
      a markdown table: base = min over A tags (A1..AN; the A0 warm-up is not passed in), cand = min over B tags, per-benchmark A/A spread =
      (max A - min A) / min A, threshold = max(2%, 3 * spread). Exit status 2 if any REGRESSION.
"""

import json
import os
import re
import sys

MIN_THRESHOLD = 0.02
SPREAD_FACTOR = 3.0


def find_exe(path):
    exe = None
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line.startswith("{"):
                continue
            msg = json.loads(line)
            if msg.get("reason") != "compiler-artifact" or not msg.get("executable"):
                continue
            target = msg.get("target", {})
            if "bench" in target.get("kind", []) and target.get("name") == "fft":
                exe = msg["executable"]
    if exe is None:
        sys.exit("ab_report.py: no bench executable named 'fft' in " + path)
    print(exe)


def load(home, tags):
    """{bench full id: {tag: median ns}} for every tag directory under home."""
    wanted = set(tags)
    data = {}
    for dirpath, _dirs, files in os.walk(home):
        tag = os.path.basename(dirpath)
        if tag not in wanted or "estimates.json" not in files or "benchmark.json" not in files:
            continue
        with open(os.path.join(dirpath, "benchmark.json"), encoding="utf-8") as f:
            full_id = json.load(f)["full_id"]
        with open(os.path.join(dirpath, "estimates.json"), encoding="utf-8") as f:
            median = json.load(f)["median"]["point_estimate"]
        data.setdefault(full_id, {})[tag] = median
    return data


def natural_key(s):
    return [int(p) if p.isdigit() else p for p in re.split(r"(\d+)", s)]


def fmt_time(ns):
    for unit, scale in (("s", 1e9), ("ms", 1e6), ("µs", 1e3)):
        if ns >= scale:
            return "%.4g %s" % (ns / scale, unit)
    return "%.4g ns" % ns


def report(args):
    opts = {"--title": "A/B benchmark"}
    i = 0
    while i < len(args):
        opts[args[i]] = args[i + 1]
        i += 2
    home, out = opts["--home"], opts["--out"]
    a_tags = [t for t in opts["--a"].split(",") if t]
    b_tags = [t for t in opts["--b"].split(",") if t]
    data = load(home, a_tags + b_tags)

    rows, counts = [], {}
    for bench in sorted(data, key=natural_key):
        per = data[bench]
        a = [per[t] for t in a_tags if t in per]
        b = [per[t] for t in b_tags if t in per]
        if not a or not b:
            verdict = "MISSING-BASE" if not a else "MISSING-CAND"
            counts[verdict] = counts.get(verdict, 0) + 1
            rows.append("| %s | %s | %s | | | | %s |" % (
                bench, fmt_time(min(a)) if a else "-", fmt_time(min(b)) if b else "-", verdict))
            continue
        base, cand = min(a), min(b)
        ratio = cand / base
        spread = (max(a) - base) / base
        threshold = max(MIN_THRESHOLD, SPREAD_FACTOR * spread)
        if ratio - 1 > threshold:
            verdict = "REGRESSION"
        elif 1 - ratio > threshold:
            verdict = "IMPROVEMENT"
        else:
            verdict = "NEUTRAL"
        counts[verdict] = counts.get(verdict, 0) + 1
        rows.append("| %s | %s | %s | %.4f (%+.2f%%) | %.2f%% (n=%d) | %.2f%% | %s |" % (
            bench, fmt_time(base), fmt_time(cand), ratio, 100 * (ratio - 1), 100 * spread, len(a),
            100 * threshold, "**%s**" % verdict if verdict != "NEUTRAL" else verdict))

    lines = ["## " + opts["--title"], "",
             "base = min median over A tags (%s); cand = min median over B tags (%s); "
             "threshold = max(%g%%, %g x A/A spread)." % (",".join(a_tags), ",".join(b_tags),
                                                           100 * MIN_THRESHOLD, SPREAD_FACTOR), "",
             "| benchmark | base | cand | cand/base | A/A spread | threshold | verdict |",
             "|---|---:|---:|---:|---:|---:|---|"]
    lines += rows if rows else ["| (no benchmarks found under %s) | | | | | | |" % home]
    lines += ["", "Summary: " + (", ".join("%s %d" % kv for kv in sorted(counts.items())) or "nothing measured")]
    text = "\n".join(lines) + "\n"
    with open(out, "w", encoding="utf-8") as f:
        f.write(text)
    sys.stdout.write(text)
    if not rows:
        sys.exit(1)
    if counts.get("REGRESSION"):
        sys.exit(2)


def main():
    if len(sys.argv) >= 3 and sys.argv[1] == "exe":
        find_exe(sys.argv[2])
    elif len(sys.argv) >= 2 and sys.argv[1] == "report":
        report(sys.argv[2:])
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
