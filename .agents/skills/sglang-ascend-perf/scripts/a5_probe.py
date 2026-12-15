#!/usr/bin/env python3
"""Read-only A5 inventory. Python 3.6+, no imports of torch or NPU initialization.

python3 a5_probe.py --label 96 --container sgl-yzy-aisbench
python3 a5_probe.py --label other-load --samples 30 --interval 2
python3 a5_probe.py --compare 96.json other.json
"""
import argparse
import collections
import concurrent.futures
import datetime
import glob
import importlib.util
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import time


def read(p):
    try:
        return Path(p).read_text(errors="replace").strip()
    except OSError:
        return ""


def cmd(*args, **opts):
    try:
        r = subprocess.run(args, input=opts.get("stdin", "").encode(),
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                           timeout=opts.get("timeout", 10),
                           env=dict(os.environ, LC_ALL="C", PYTHONDONTWRITEBYTECODE="1"))
        if r.returncode == 0:
            return r.stdout.decode(errors="replace").strip()
    except (OSError, subprocess.TimeoutExpired):
        pass
    return ""


def kv(text, sep=":"):
    return {k.strip(): v.strip() for k, v in
            (s.split(sep, 1) for s in text.splitlines() if sep in s)}


def pick(d, keys):
    return {k: d[k] for k in keys if d.get(k)}


def files(path, names):
    return {k: v for k, v in ((n, read(Path(path)/n)) for n in names.split()) if v}


def version(path):
    d = kv(read(path), "=")
    return pick(d, "Version version innerversion Innerversion package_version ascendhal_version".split())


def hist(items):
    return dict(sorted(collections.Counter(str(x) for x in items if x != "").items()))


def cgroup():
    limits = {}
    for row in read("/proc/self/cgroup").splitlines():
        _, subs, path = row.split(":", 2)
        for sub in subs.split(","):
            names = {"": "cpu.max cpuset.cpus.effective cpuset.mems.effective memory.max pids.max",
                     "cpu": "cpu.cfs_quota_us cpu.cfs_period_us",
                     "cpuset": "cpuset.cpus cpuset.mems", "memory": "memory.limit_in_bytes",
                     "pids": "pids.max"}.get(sub)
            if not names:
                continue
            for parent in dict.fromkeys((sub, subs)):
                root = Path("/sys/fs/cgroup")/parent
                rel = os.path.normpath("/"+path).strip("/")
                values = files(root/rel, names) or files(root, names)
                if values:
                    limits.update(values)
                    break
    status = kv(read("/proc/self/status"))
    limits.update(pick(status, ["Cpus_allowed_list", "Mems_allowed_list"]))
    try:
        limits["shm_MiB"] = shutil.disk_usage("/dev/shm").total // 1048576
    except OSError:
        pass
    return limits


def runtime(skus):
    result = {"python": platform.python_version(), "limits": cgroup()}
    base = Path("/usr/local/Ascend")
    roots = [Path(os.environ[k]) for k in ("ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME")
             if os.environ.get(k)]
    roots += [base/"ascend-toolkit/latest", base/"cann"] + sorted(base.glob("cann-*"))
    for root in roots:
        arch = root/(platform.machine()+"-linux")
        if not (arch/"ascend_toolkit_install.info").exists() and not (arch/"data/platform_config").is_dir():
            continue
        result["CANN"] = version(arch/"ascend_toolkit_install.info")
        result["OPP"] = version(root/"opp/version.info")
        for sku in skus:
            if not re.fullmatch(r"[A-Za-z0-9_-]+", sku):
                continue
            ini = read(arch/"data/platform_config"/(sku+".ini"))
            if ini:
                result.setdefault("CANN_platform", {})[sku] = pick(
                    kv(ini, "="), ("SoC_version NpuArch ai_core_cnt cube_core_cnt vector_core_cnt "
                                   "ai_cpu_cnt cube_freq vec_freq memory_size l2_size l1_size ub_size "
                                   "l0_a_size l0_b_size l0_c_size").split())
        break
    result["ATB"] = pick(kv(read(base/"nnal/atb/latest/version.info")),
                         ["Ascend-cann-atb", "Ascend-cann-atb Version"])
    packages = {}
    for directory in sys.path:
        if not directory or not os.path.isdir(directory):
            continue
        for entry in glob.glob(os.path.join(directory, "*.dist-info")):
            name, _, ver = Path(entry).name[:-10].partition("-")
            if name.lower().replace("-", "_") in (
                    "torch", "torch_npu", "sglang", "sgl_kernel_npu", "triton", "triton_ascend",
                    "triton_dist", "deep_ep", "deep_gemm", "deep_gemm_ascend", "memfabric_hybrid",
                    "mooncake_transfer_engine_memfabric", "cannbotdsl", "transformers", "tilelang"):
                packages.setdefault(name, ver)
    result["packages"] = packages
    try:
        s = importlib.util.find_spec("sglang")
        if s and s.origin:
            sha = cmd("git", "-C", str(Path(s.origin).parent), "rev-parse", "HEAD")
            if re.fullmatch("[0-9a-f]{40}", sha):
                result["sglang_commit"] = sha
    except (ImportError, ValueError, OSError):
        pass
    result["probe_env"] = pick(os.environ, (
        "CPU_AFFINITY_CONF SGLANG_SET_CPU_AFFINITY OMP_NUM_THREADS MKL_NUM_THREADS "
        "HCCL_BUFFSIZE DEEPEP_HCCL_BUFFSIZE HCCL_OP_EXPANSION_MODE HCCL_SOCKET_IFNAME "
        "GLOO_SOCKET_IFNAME ASCEND_LAUNCH_BLOCKING ASCEND_RT_VISIBLE_DEVICES ASCEND_VISIBLE_DEVICES "
        "TASK_QUEUE_ENABLE STREAMS_PER_DEVICE PYTORCH_NPU_ALLOC_CONF").split())
    return result


def host():
    cpu = kv(cmd("lscpu"))
    result = {"kernel": platform.release(), "os": kv(read("/etc/os-release"), "=").get("PRETTY_NAME", "").strip('"'),
              "driver": version("/usr/local/Ascend/driver/version.info"),
              "firmware": version("/usr/local/Ascend/firmware/version.info"),
              "DMI": files("/sys/class/dmi/id", "bios_vendor bios_version bios_date product_name board_name board_version"),
              "CPU": {k: v for k, v in cpu.items() if re.match(
                  r"^(Architecture|Vendor ID|Model name|Stepping|CPU\(s\)$|On-line CPU|Thread|Core|Socket|Frequency boost|CPU (max|min) MHz|L\d.*cache|NUMA)", k)}}
    root = Path("/sys/devices/system/cpu")
    result["CPU"].update(files(root, "online offline isolated nohz_full smt/active cpufreq/boost"))
    result["CPU_policies"] = {}
    for key in "scaling_driver scaling_governor scaling_min_freq scaling_max_freq energy_performance_preference".split():
        values = hist(read(p) for p in root.glob("cpu[0-9]*/cpufreq/"+key))
        if values:
            result["CPU_policies"][key] = values
    result["NUMA"] = {}
    for p in sorted(Path("/sys/devices/system/node").glob("node[0-9]*")):
        result["NUMA"][p.name] = files(p, "cpulist distance")
        m = re.search(r"MemTotal:\s+(\d+)", read(p/"meminfo"))
        if m:
            result["NUMA"][p.name]["RAM_GiB"] = round(int(m[1])/1048576, 2)
    result["RAM"] = pick(kv(read("/proc/meminfo")), "MemTotal SwapTotal HugePages_Total Hugepagesize".split())
    dimms = cmd("dmidecode", "-t", "17")
    if dimms:
        slots = {}
        for d in map(kv, dimms.split("Memory Device\n")):
            if "Size" not in d:
                continue
            loc = d.get("Locator") or "unknown"
            if loc in slots:
                loc += "-"+str(len(slots))
            slots[loc] = ("empty" if "No Module" in d["Size"] else " / ".join(
                d.get(s, "?") for s in ("Size", "Type", "Speed", "Configured Memory Speed")))
        result["DIMM_slots"] = slots
        result["DIMMs"] = hist(v for v in slots.values() if v != "empty")
    result["kernel_settings"] = files("/proc/sys", "kernel/numa_balancing kernel/sched_autogroup_enabled vm/swappiness vm/zone_reclaim_mode")
    result["kernel_settings"].update(files("/sys/kernel/mm/transparent_hugepage", "enabled defrag"))
    result["links"] = {}
    for p in sorted(Path("/sys/class/net").glob("*")):
        if (p/"device").exists():
            result["links"][p.name] = files(p, "operstate speed mtu device/numa_node device/current_link_speed device/current_link_width")
    for cls, pattern, keys in (("ubcore", "*/port[0-9]*", "state active_width active_speed active_mtu max_mtu"),
                               ("infiniband", "*/ports/*", "state phys_state rate active_mtu")):
        for p in sorted((Path("/sys/class")/cls).glob(pattern)):
            result["links"][str(p.relative_to("/sys/class"))] = files(p, keys)
    return result


def smi(kind, card):
    text = cmd("npu-smi", "info", "-t", kind, "-i", card)
    if "Usage: npu-smi" in text:
        return {}
    d = kv(text)
    return {k: v for k, v in d.items() if k != "NPU ID" and v and
            not re.search(r"serial|uuid|ddie|address|\b(sn|mac|ip)\b|error information", k, re.I)}


def inventory(card):
    b = pick(smi("board", card), ("Product Name|NPU Name|Chip Name|Chip Version|Model|Software Version|"
             "Firmware Version|Compatibility|Board ID|Main Board ID|PCB ID|BOM ID|Part Number|Device ID|Chip Count").split("|"))
    m = smi("memory", card)
    b.update(pick(m, ["HBM Capacity(MB)", "HBM Manufacturer ID", "DDR Capacity(MB)"]))
    b.update(pick(smi("common", card), ["Aicore Count", "Aicore Freq(MHZ)"]))
    state = {}
    for key in ("health", "ecc", "sio-info"):
        data = smi(key, card)
        if data:
            state[key] = data
    return b, state


def sample(card):
    start = time.monotonic()
    data = {}
    for kind in ("common", "memory", "usages"):
        data.update(smi(kind, card))
    fields = {"MHz": "Aicore curFreq(MHZ)", "AIC%": "Aicore Usage Rate(%)", "Cube%": "Aicube Usage Rate(%)",
              "Vec%": "Aivector Usage Rate(%)", "AICPU%": "Aicpu Usage Rate(%)", "NPU%": "NPU Utilization(%)",
              "HBM%": "HBM Usage Rate(%)", "HBM_BW%": "HBM Bandwidth Usage Rate(%)",
              "HBM_MHz": "HBM Clock Speed(MHz)", "HBM_C": "HBM Temperature(C)",
              "C": "Temperature(C)", "W": "NPU Real-time Power(W)"}
    out = {"query_s": round(time.monotonic()-start, 3)}
    for key, name in fields.items():
        try:
            out[key] = float(data.get(name, ""))
        except ValueError:
            pass
    return out


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="milliseconds")


def collect(a):
    cards = sorted(set(re.findall(r"NPU ID\s*:\s*(\d+)", cmd("npu-smi", "info", "-l"))), key=int)
    if not cards:
        cards = sorted(set(re.findall(r"^\s*(\d+)\s+\d+\s+\d+", cmd("npu-smi", "info", "-m"), re.M)), key=int)
    cfg = host()
    warnings = []
    if not cards:
        warnings.append("No NPU detected. Check npu-smi info -l and driver permissions.")
    topo = cmd("npu-smi", "info", "-t", "topo")
    cfg["topology"] = {row.split()[0]: " ".join(row.split()[1:]) for row in topo.splitlines()
                       if re.match(r"^\s*NPU\d+\s+", row) and "Affinity" not in row}
    cfg["cards"], health, samples, skus = {}, {}, [], set()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for c, (b, state) in zip(cards, pool.map(inventory, cards)):
            cfg["cards"][c], health[c] = b, state
            if "Chip Name" in b and "NPU Name" in b:
                skus.add(b["Chip Name"]+"_"+b["NPU Name"])
            if not all(k in b for k in ("Chip Name", "NPU Name", "Aicore Count", "Aicore Freq(MHZ)", "HBM Capacity(MB)")):
                warnings.append("NPU "+c+" incomplete spec. Check npu-smi info -t common/board/memory.")
        cfg["runtime"] = runtime(sorted(skus))
        if a.container:
            code = read(__file__)
            text = cmd("docker", "exec", "-i", a.container, "python3", "-B", "-", "--runtime-only",
                       *sorted(skus), stdin=code, timeout=35)
            try:
                cfg["container"] = json.loads(text.splitlines()[-1])
            except (ValueError, IndexError):
                warnings.append("Container lookup failed. Check docker exec <container> python3 -V.")
        for sku in sorted(skus):
            if not any(sku in cfg.get(k, {}).get("CANN_platform", {}) for k in ("runtime", "container")):
                warnings.append("No matching CANN platform file for "+sku+". Try --container NAME.")
        if not cfg.get("DIMM_slots"):
            warnings.append("No DIMM data. Host root and dmidecode may be required.")
        if not cfg["topology"]:
            warnings.append("NPU topology unavailable.")
        print("Sampling {} NPU(s), {} round(s) ...".format(len(cards), a.samples), file=sys.stderr, flush=True)
        for i in range(a.samples):
            t = time.monotonic()
            snap = {"utc": now(), "loadavg": os.getloadavg(),
                    "memory": pick(kv(read("/proc/meminfo")), ["MemAvailable", "SwapFree", "HugePages_Free"])}
            khz = [int(v) for v in (read(p) for p in Path("/sys/devices/system/cpu").glob("cpu[0-9]*/cpufreq/scaling_cur_freq")) if v.isdecimal()]
            if khz:
                snap["cpu_MHz_min_avg_max"] = [round(x/1000, 1) for x in (min(khz), sum(khz)/len(khz), max(khz))]
            snap["cards"] = dict(zip(cards, pool.map(sample, cards)))
            snap["elapsed_s"] = round(time.monotonic()-t, 3)
            samples.append(snap)
            if i+1 < a.samples:
                time.sleep(max(0, a.interval-(time.monotonic()-t)))
    for card in cards:
        for metric in ("MHz", "AIC%", "HBM_MHz", "HBM_BW%"):
            count = sum(metric in s["cards"][card] for s in samples)
            if count != len(samples):
                warnings.append("NPU {} {} has {}/{} samples".format(card, metric, count, len(samples)))
    edac = {p.name: files(p, "ce_count ue_count") for p in Path("/sys/devices/system/edac/mc").glob("mc[0-9]*")}
    return {"format": 1, "label": a.label, "static": cfg, "health": health, "host_edac": edac,
            "samples": samples, "warnings": warnings}


def flat(d, prefix=""):
    for k, v in d.items():
        if isinstance(v, dict):
            yield from flat(v, prefix+k+".")
        else:
            yield prefix+k, str(v)


def summary(report):
    cfg = report["static"]
    yield "=== {} | {} | {} sample(s) ===".format(report["label"], report["samples"][0]["utc"], len(report["samples"]))
    cpu = cfg["CPU"]
    yield "{} | {} | {} sockets x {} cores x {} threads | {} NUMA".format(
        cfg["DMI"].get("product_name","-"), cpu.get("Model name","-"), cpu.get("Socket(s)","-"),
        cpu.get("Core(s) per socket","-"), cpu.get("Thread(s) per core","-"), cpu.get("NUMA node(s)","-"))
    if cfg.get("DIMM_slots"):
        empty = [k for k,v in cfg["DIMM_slots"].items() if v=="empty"]
        yield "DIMMs: {} | empty: {}".format(cfg["DIMMs"], ", ".join(empty) or "none")
    for role in ("runtime", "container"):
        rt = cfg.get(role, {})
        if rt.get("CANN"):
            yield role+" CANN: "+str(rt["CANN"])
        for sku, d in sorted(rt.get("CANN_platform", {}).items()):
            yield "{} {} (CANN config) Cube={} Vector={} AI_CPU={} cube/vec MHz={}/{} L2 bytes={}".format(
                role, sku, *(d.get(k,"-") for k in ("cube_core_cnt", "vector_core_cnt", "ai_cpu_cnt", "cube_freq", "vec_freq", "l2_size")))
    yield "NPU  Chip_SKU                 AIC  AIC_freq_MHz  HBM_MB  Health  Firmware"
    for c, b in cfg["cards"].items():
        yield "{:4} {:24} {:4} {:13} {:7} {:7} {}".format(
            c, b.get("Chip Name", "?")+"_"+b.get("NPU Name", "?"), b.get("Aicore Count", "-"),
            b.get("Aicore Freq(MHZ)", "-"), b.get("HBM Capacity(MB)", "-"),
            report["health"][c].get("health", {}).get("Health Status", "-"), b.get("Firmware Version", "-"))
    yield "Sampled values (min/avg/max for multiple readings). Idle clocks do not indicate sustained speed."
    metrics = "MHz AIC% Cube% Vec% AICPU% NPU% HBM% HBM_BW% HBM_MHz C HBM_C W".split()
    yield "NPU | "+" | ".join(metrics)
    for c in cfg["cards"]:
        values = []
        for name in metrics:
            xs = [s["cards"][c][name] for s in report["samples"] if name in s["cards"][c]]
            values.append("-" if not xs else "{:g}".format(xs[0]) if min(xs)==max(xs) else
                          "{:g}/{:.1f}/{:g}".format(min(xs), sum(xs)/len(xs), max(xs)))
        yield c+" | "+" | ".join(values)
    s = report["samples"][-1]
    yield "Last CPU MHz min/avg/max {} | load {} | {}".format(s.get("cpu_MHz_min_avg_max","-"), s["loadavg"], s["memory"])
    for w in report["warnings"]:
        yield "WARNING "+w


def describe(report):
    yield from summary(report)
    yield "=== Configuration (CPU policies in kHz, CANN sizes in bytes, UB port codes are raw) ==="
    for k, v in sorted(flat(report["static"])):
        yield k+" = "+v
    yield "=== Health and cumulative counters ==="
    for k, v in sorted(flat(report["health"])):
        yield k+" = "+v
    for k, v in sorted(flat(report.get("host_edac", {}))):
        yield "host_edac."+k+" = "+v


def compare(paths):
    reports = [json.loads(Path(p).read_text(encoding="utf-8")) for p in paths]
    for r in reports:
        yield from summary(r)
    for key in ("static", "health", "host_edac"):
        yield "=== {} differences | ".format(key)+" | ".join(r["label"] for r in reports)+" ==="
        data = [dict(flat(r.get(key, {}))) for r in reports]
        groups = {}
        for name in sorted(set().union(*data)):
            vals = tuple(d.get(name, "<missing>") for d in data)
            if len(set(vals)) > 1:
                groups.setdefault((re.sub(r"^cards\.\d+\.|^\d+\.", "", name), vals), []).append(name)
        if not groups:
            yield "No differences in the collected fields."
        for (field, vals), names in groups.items():
            keyname = names[0] if len(names)==1 else "NPU[{}].{}".format(
                ",".join(re.sub("^cards\\.", "", n).split(".")[0] for n in names), field)
            yield keyname+" | "+" | ".join(vals)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--label", default="a5-"+datetime.datetime.now().strftime("%Y%m%d-%H%M%S"))
    p.add_argument("--container", help="also query packages, CANN and cgroups inside this running Docker container")
    p.add_argument("--samples", type=int, default=1, help="number of read-only telemetry rounds")
    p.add_argument("--interval", type=float, default=2, help="minimum seconds between round starts")
    p.add_argument("--compare", nargs="+", metavar="REPORT.json")
    p.add_argument("--out-dir", default=".")
    a = p.parse_args()
    if a.compare:
        if len(a.compare)<2:
            p.error("provide two or more JSON files")
        print("\n".join(compare(a.compare)))
        return
    if not re.fullmatch("[A-Za-z0-9_-][A-Za-z0-9_.-]*", a.label) or a.samples<1 or not 1<=a.interval<=3600:
        p.error("use an alphanumeric label, --samples >= 1 and --interval 1..3600")
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = a.label
    if any((out/(stem+ext)).exists() for ext in (".txt",".json")):
        stem += "-"+datetime.datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    report = collect(a)
    text = "\n".join(describe(report))+"\n"
    with (out/(stem+".json")).open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, sort_keys=True)
    with (out/(stem+".txt")).open("x", encoding="utf-8") as f:
        f.write(text)
    print("\n".join(summary(report)))
    print("Full report:", out/(stem+".txt"), out/(stem+".json"))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--runtime-only"]:
        print(json.dumps(runtime(sys.argv[2:])))
    else:
        main()
