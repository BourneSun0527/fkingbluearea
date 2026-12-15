"""Read original AISBench results or audit SGLang steady-decode artifacts offline."""
import argparse
import csv
import io
import json
import math
import re
import statistics
import sys
import zipfile
from collections import defaultdict
from pathlib import Path


def require(ok, message):
    if not ok:
        raise ValueError(message)


def aisbench(args):
    path = args.source
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    total = int(data["Total Requests"]["total"])
    good = int(data["Success Requests"]["total"])
    bad = int(data["Failed Requests"]["total"])
    require(total > 0 and min(good, bad) >= 0 and good + bad == total, "Inconsistent request counts")
    rate = data["Output Token Throughput"]["total"]
    match = re.fullmatch(r"([\d.]+)\s*(?:token/s|tokens/s|tok/s)", str(rate))
    require(match and args.cards > 0, "Expected output token/s and positive --cards")
    with path.with_suffix(".csv").open(encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["Stage"] == "total"]
    metrics = {r["Performance Parameters"]: r for r in rows}
    require(len(rows) == len(metrics), "Duplicate total rows")
    for key in ("TTFT", "TPOT"):
        row = metrics[key]
        require(int(row["N"]) == good, "CSV N differs from JSON successful requests")
    return dict(source="AISBench", requests=total, successful=good, failed=bad,
                max_concurrency=data.get("Max Concurrency", {}).get("total"),
                output_rate_original=rate, cards=args.cards,
                output_tok_s_per_card=float(match[1])/args.cards,
                latency={k: {q: metrics[k][q] for q in ("Average", "P99")}
                         for k in ("TTFT", "TPOT", "ITL") if k in metrics},
                warnings=["Failed requests present, check validity"] if bad else [])


class Artifacts:
    """Only read the benchmark's small data files. Never extract a supplied zip."""

    def __init__(self, path):
        self.files = {}
        self.archive = None
        if path.is_dir():
            entries = path.iterdir()
        else:
            self.archive = zipfile.ZipFile(path)
            entries = self.archive.namelist()
        folders = set()
        for entry in entries:
            name = Path(entry).name
            if re.fullmatch(r"(rank-\d+\.json|host-timing-dp\d+\.csv|result\.json)", name):
                folders.add(str(Path(entry).parent))
                require(len(folders) == 1 and name not in self.files, "Select a single run / batch directory")
                self.files[name] = entry

    def read(self, name):
        entry = self.files[name]
        if self.archive:
            return self.archive.read(entry).decode("utf-8-sig")
        return entry.read_text(encoding="utf-8-sig")


def host_report(files, dp, first, last):
    # Inclusive host spans can nest. Pair only within the same iteration and rank.
    times = defaultdict(list)
    missing = []
    unpaired = 0
    for rank in range(dp):
        name = "host-timing-dp%d.csv" % rank
        if name not in files.files:
            missing.append(rank)
            continue
        active = defaultdict(list)
        for r in csv.DictReader(io.StringIO(files.read(name))):
            it = int(r["forward_iter"])
            if not first < it <= last:
                continue
            require(int(r["dp_rank"]) == rank, "Wrong rank in "+name)
            event, _, side = r["event"].rpartition("_")
            key = (it, event)
            t = int(r["monotonic_ns"])
            if side == "enter":
                active[key].append(t)
            elif side == "exit":
                if not active[key]:
                    unpaired += 1
                    continue
                dt = t - active[key].pop()
                require(dt >= 0, "Reversed timing in "+name)
                times[event].append((dt/1000, rank, it))
        unpaired += sum(map(len, active.values()))
    spans = {}
    for event, values in times.items():
        values.sort()
        maximum, rank, it = values[-1]
        spans[event] = dict(n=len(values), p50_us=statistics.median(v[0] for v in values),
                            p95_us=values[math.ceil(len(values)*.95)-1][0],
                            max_us=maximum, max_rank=rank, max_iter=it)
    return dict(inclusive_spans_do_not_sum=spans, missing_ranks=missing, unpaired=unpaired)


def decode(args):
    files = Artifacts(args.source)
    result = json.loads(files.read("result.json")) if "result.json" in files.files else {}
    dp = args.dp if args.dp is not None else result.get("dp")
    steps = args.steps if args.steps is not None else result.get("decode_window_steps")
    require(dp and dp > 0 and steps and steps > 0 and args.warmup >= 0,
            "Supply --dp and --steps if result.json is absent")
    require(dp == result.get("dp", dp) and steps == result.get("decode_window_steps", steps),
            "Arguments disagree with result.json")
    ranks = {int(n[5:-5]) for n in files.files if n.startswith("rank-")}
    expected = set(range(dp))
    require(ranks == expected, "Missing ranks %s, unexpected ranks %s" %
            (sorted(expected-ranks), sorted(ranks-expected)))
    clocks = []
    for rank in range(dp):
        rows = json.loads(files.read("rank-%d.json" % rank))
        clock = {}
        prev = -1
        for it, t, *_ in rows:
            require(isinstance(it, int) and it > prev and math.isfinite(t)
                    and (not clock or t > clock[prev]), "Invalid trace at rank %s" % rank)
            clock[it], prev = t, it
        clocks.append(clock)
    common = sorted(set.intersection(*(set(r) for r in clocks)))
    needed = args.warmup + steps + 1
    start = end = None
    longest = streak = 0
    for i, it in enumerate(common):
        streak = streak+1 if i and it == common[i-1]+1 else 1
        longest = max(longest, streak)
        if streak == needed and end is None:
            start, end = it-steps, it
    report = dict(dp=dp, shared_points=len(common), required_points=needed,
                  longest_streak=longest, eligible_per_rank=list(map(len, clocks)),
                  eligible_range_per_rank=[[min(r), max(r)] if r else [] for r in clocks],
                  window_valid=end is not None)
    if end is None:
        return report
    seconds = [r[end]-r[start] for r in clocks]
    sps = steps/seconds[0]
    report.update(first_iter=start, last_iter=end, steps=steps, rank0_sps=sps,
                  rank0_seconds=seconds[0], median_seconds=statistics.median(seconds),
                  slowest_rank=seconds.index(max(seconds)), slowest_seconds=max(seconds))
    if result:
        require((start, end) == (result["first_iter"], result["last_iter"]),
                "Window differs from result.json. Check warmup, run ID and observer version")
        b, n, a = (result[k] for k in ("batch_per_dp", "nextn", "assumed_acceptance"))
        require(b > 0 and n >= 0 and 0 <= a <= 1, "Bad batch, nextn or acceptance")
        speed = sps*(1+n*a)
        metrics = dict(decode_avg_sps=sps, decode_tokens_per_s_per_device=sps*b*(1+n),
                       plot_tokens_per_s_per_device=speed*b, plot_tokens_per_s_per_user=speed)
        report.update(assumed_tpot_ms=1000/speed, assumed_acceptance=a,
                      nextn=n, batch_per_dp=b, projected_not_actual=metrics)
        report["mismatched_fields"] = [k for k,v in metrics.items()
                                       if k not in result or not math.isclose(v, result[k], rel_tol=1e-6)]
    if args.host:
        report["host"] = host_report(files, dp, start, end)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="mode", required=True)
    a = subs.add_parser("aisbench", help="same-stem JSON and CSV")
    a.add_argument("source", type=Path)
    a.add_argument("--cards", type=int, required=True)
    d = subs.add_parser("decode", help="one steady-decode directory or zip")
    d.add_argument("source", type=Path)
    d.add_argument("--warmup", type=int, required=True)
    d.add_argument("--steps", type=int)
    d.add_argument("--dp", type=int)
    d.add_argument("--host", action="store_true")
    args = parser.parse_args()
    try:
        report = aisbench(args) if args.mode == "aisbench" else decode(args)
    except (OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, allow_nan=False))
    if report.get("window_valid") is False or report.get("mismatched_fields") or report.get("failed"):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
