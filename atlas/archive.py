"""Pinned, streaming extraction from the FAIR Benchmark Hub.

The public panel combines raw repetitions and failed trials. It does not imply that
a historical executable or a particular accuracy check was preserved.
"""

from __future__ import annotations

import gzip
import hashlib
import heapq
import json
import math
import statistics as st
from pathlib import Path

from .core import ROOT, atomic, canonical, read
from .metrics import numeric
from .policy import Arm, Device, Label

PROFILES = read(ROOT / "protocols/devices.json")
DEVICES = {key: Device(key, *value) for key, value in PROFILES["profiles"].items()}
HUB = read(ROOT / "protocols/hub.json")
FAMILIES = ("gemm", "convolution", "dedispersion", "hotspot")
KNOWN = FAMILIES[:2]
COMPONENTS = (
    "compile_time",
    "verification_time",
    "benchmark_time",
    "strategy_time",
    "framework_time",
)
PANEL = 144
REFERENCES = 16


def check_blob(path, sha):
    h = hashlib.sha1(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    if h.hexdigest() != sha:
        raise ValueError("upstream Git object mismatch: " + path.name)


def records(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        # Upstream A6000 convolution was repacked on a single line.
        # Keep large native-format spaces streaming, even when the file is incomplete JSON.
        first = stream.readline()
        if '"cache":' in first:
            compact = json.loads(first)
            rows = compact.pop("cache")
            yield compact
            for key, row in rows.items():
                yield key, json.dumps(row)
            return
        header = [first]
        for line in stream:
            if line.strip().startswith('"cache":'):
                break
            header.append(line)
        meta = json.loads("".join(header).rstrip().rstrip(",") + "}")
        yield meta
        for line in stream:
            line = line.strip().rstrip(",")
            if not line or line.startswith("}"):
                continue
            key, data = line.split(":", 1)
            yield key.strip('"'), data


def domain(path, family):
    """Hash only the source configuration keys. Do not condition on valid runtimes."""
    stream = records(path)
    meta = next(stream)
    steps = (
        meta["tune_params_keys"].index("temporal_tiling_factor") if family == "hotspot" else None
    )
    keys = (k for k, _ in stream if steps is None or k.split(",")[steps] == "2")
    panel = heapq.nsmallest(
        PANEL, keys, key=lambda k: hashlib.sha256(f"atlas:v1:{family}:{k}".encode()).digest()
    )
    if len(set(panel)) != PANEL:
        raise ValueError("insufficient distinct schedules")
    return panel


def load_record(data, key, meta):
    obj = json.loads(data)
    if ",".join(str(obj[p]) for p in meta["tune_params_keys"]) != key:
        raise ValueError("cache key does not encode schedule")
    samples = obj.get("times", [])
    valid = (
        type(samples) is list
        and len(samples) == 32
        and all(numeric(x) and x > 0 for x in samples)
        and numeric(obj["time"])
        and obj["time"] > 0
    )
    agrees = valid and math.isclose(st.fmean(samples), obj["time"], rel_tol=1e-5, abs_tol=1e-7)
    return dict(
        time_ms=obj.get("time"),
        times_ms=samples,
        mean_agrees=agrees,
        components_ms={k: obj.get(k) for k in COMPONENTS},
        status="ok" if valid else "failed",
    )


def extract(path, device, family, keys):
    path = Path(path)
    sha = HUB["blobs"][device][family]
    check_blob(path, sha)
    stream = records(path)
    meta = next(stream)
    wanted = set(keys)
    found = {}
    for key, data in stream:
        if key not in wanted:
            continue
        if key in found:
            raise ValueError("duplicate row")
        found[key] = load_record(data, key, meta)
    return dict(
        device=device,
        reported_name=meta["device_name"],
        family=family,
        blob=sha,
        params=meta["tune_params_keys"],
        shape=meta["problem_size"],
        keys=keys,
        rows=[
            found.get(k, dict(status="absent", times_ms=[], time_ms=None, components_ms={}))
            for k in keys
        ],
    )


def store_panel(path, panel):
    atomic(path, gzip.compress(canonical(panel).encode(), compresslevel=6, mtime=0))


def load_panel(path):
    with gzip.open(path, "rt") as stream:
        return json.load(stream)


def descriptor(panel, i):
    family, params = panel["family"], panel["params"]
    x = dict(zip(params, map(int, panel["keys"][i].split(",")), strict=True))
    if family == "gemm":
        block = x["MDIMC"] * x["NDIMC"]
        width = x["MWG"] * x["NWG"] / block
        striped = 0.5 * (x["STRM"] + x["STRN"])
        extra = (
            x["SA"],
            x["SB"],
            math.log2(x["VWM"]) / 3,
            math.log2(x["VWN"]) / 3,
            math.log2(x["MDIMC"] / x["NDIMC"]) / 2,
            math.log2(x["KWG"]) / 5,
        )
    else:
        block = x["block_size_x"] * x["block_size_y"]
        width = x["tile_size_x"] * x["tile_size_y"]
        striped = float(x.get("tile_stride_x", x.get("use_shmem", x.get("sh_power", 0))))
        extra = (
            math.log2(x["block_size_x"]) / 5,
            math.log2(x["block_size_y"]) / 5,
            math.log2(x["tile_size_x"]) / 3,
            math.log2(x["tile_size_y"]) / 3,
            x.get("read_only", 0),
            x.get("use_padding", 0),
            x.get("tile_stride_y", 0),
            x.get("loop_unroll_factor_t", 1) - 1,
        )
    group = {
        "gemm": "compute",
        "convolution": "compute",
        "dedispersion": "memory",
        "hotspot": "fused",
    }[family]
    return Arm(
        family,
        family,
        group,
        f"c{i:03d}",
        math.log2(math.prod(panel["shape"])),
        0.0,
        0.0,
        math.log2(block),
        math.log2(width),
        striped,
        extra,
    )


def prefix_ok(row):
    # An explicit upstream failure supersedes stale timings (seen in A6000).
    # Only the first eight observations may affect discovery.
    samples = row["times_ms"]
    return (
        not isinstance(row["time_ms"], str)
        and isinstance(samples, list)
        and len(samples) >= 8
        and all(numeric(x) and x > 0 for x in samples[:8])
    )


def complete(row):
    samples = row["times_ms"]
    return prefix_ok(row) and len(samples) == 32 and all(numeric(x) and x > 0 for x in samples)


def time_ms(row, phase):
    # Never use the held-back suffix for choosing candidates or the incumbent.
    segment = {"choose": slice(0, 8), "gate": slice(8, 20), "score": slice(20, 32)}[phase]
    usable = prefix_ok(row) if phase == "choose" else complete(row)
    return st.median(row["times_ms"][segment]) if usable else None


def incumbent(panel):
    refs = panel["rows"][:REFERENCES]
    return min(
        (i for i, r in enumerate(refs) if prefix_ok(r)),
        key=lambda i: time_ms(refs[i], "choose"),
        default=None,
    )


def gain(panel, idx, phase):
    t = time_ms(panel["rows"][idx], phase)
    if t is None:
        return None
    index = incumbent(panel)
    if index is None:
        return None
    ref = time_ms(panel["rows"][index], phase)
    return ref / t if ref is not None else None


def training(panels):
    """Do not pass novel-family panels to this function."""
    sources = {}
    for device in PROFILES["source"]:
        rows = []
        for family in KNOWN:
            panel = panels[device, family]
            for i in range(REFERENCES, PANEL):
                ratio = gain(panel, i, "choose")
                rows.append(Label(descriptor(panel, i), math.log(ratio) if ratio else -2.0))
        sources[DEVICES[device]] = rows
    return sources
