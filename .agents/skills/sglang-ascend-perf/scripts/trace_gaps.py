"""Find gaps in the union of selected Ascend Hardware tasks in trace_view.json."""
import argparse
import collections
import gzip
import json
import math
import zipfile
from decimal import Decimal
from pathlib import Path

DEFAULT = "AI_CORE,AI_VECTOR_CORE,MIX_AIC,MIX_AIV,AI_CPU,SDMA_SQE,UBDMA,SDMA"


def read_trace(path):
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as z:
            names = [n for n in z.namelist() if Path(n).name == "trace_view.json"]
            if len(names) != 1:
                raise ValueError("Provide just one trace_view.json, found %d" % len(names))
            with z.open(names[0]) as f:
                data = json.load(f)
    else:
        with (gzip.open if path.suffix == ".gz" else open)(path, "rb") as f:
            data = json.load(f)
    return data["traceEvents"] if isinstance(data, dict) else data


def analyze(events, args):
    labels = {str(e["pid"]): e.get("args", {}).get("name") for e in events
              if e.get("ph") == "M" and e.get("name") == "process_name"}
    devices = [pid for pid, label in labels.items() if label == "Ascend Hardware"]
    if args.pid is None and len(devices) != 1:
        raise ValueError("Choose one hardware PID with --pid. Process labels: "+str(labels))
    pid = args.pid or devices[0]
    counts = collections.Counter()
    rows = []
    kinds = set(args.types.split(","))
    for e in events:
        if e.get("ph") != "X" or str(e.get("pid")) != pid:
            continue
        task = str(e.get("args", {}).get("Task Type", "<missing>"))
        counts[task] += 1
        if task not in kinds or float(e["dur"]) <= 0:
            continue
        # Epoch timestamps in microseconds lose sub-microsecond precision as floats.
        start = Decimal(str(e["ts"]))
        stop = start + Decimal(str(e["dur"]))
        rows.append((start, stop, str(e.get("name")), str(e.get("tid"))))
    if not rows:
        raise ValueError("No selected task types. Available: "+str(counts))
    rows.sort()
    origin, right, prev, tid = rows[0]
    gaps = []
    for left, end, name, stream in rows[1:]:
        if left > right:
            gaps.append(dict(start_us=str(right), offset_us=float(right-origin),
                             gap_us=float(left-right), before=prev, after=name,
                             before_tid=tid, after_tid=stream))
        if end > right:
            right, prev, tid = end, name, stream
    gaps.sort(key=lambda g: g["gap_us"], reverse=True)
    span = float(right-origin)
    total = math.fsum(g["gap_us"] for g in gaps)
    return dict(pid=pid, all_task_counts=counts, included=sorted(kinds.intersection(counts)),
                excluded=sorted(set(counts)-kinds), observed_span_us=span,
                uncovered_us=total, uncovered_pct=100*total/span,
                gaps_at_threshold=sum(g["gap_us"] >= args.min_us for g in gaps),
                largest=[g for g in gaps[:args.top] if g["gap_us"] >= args.min_us])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trace", type=Path, help="JSON, JSON.gz or zip containing exactly one trace_view.json")
    p.add_argument("--pid", help="single Ascend Hardware process")
    p.add_argument("--types", default=DEFAULT, help="comma-separated Task Type allowlist")
    p.add_argument("--min-us", type=float, default=50)
    p.add_argument("--top", type=int, default=10)
    args = p.parse_args()
    if args.top < 1 or args.min_us < 0:
        p.error("Use positive --top and non-negative --min-us")
    try:
        result = analyze(read_trace(args.trace), args)
    except (ValueError, OSError, KeyError, TypeError, zipfile.BadZipFile) as exc:
        p.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
