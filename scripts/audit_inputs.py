"""Audit the published subset against upstream Git objects without the importer.

Reads adjacent full caches one at a time. This code deliberately imports no atlas
module. A changed domain, a dropped failure, altered repetitions or missing
component times must cause the audit to fail, even for an unused configuration.
"""

from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import json
import math
import statistics
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COSTS = ("benchmark_time", "compile_time", "framework_time", "strategy_time", "verification_time")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def load(path):
    with gzip.open(path, "rb") as stream:
        return json.load(stream)


def valid(x):
    return type(x) in (int, float) and math.isfinite(x) and x > 0


def row_from_origin(obj):
    if obj is None:
        return dict(status="absent", time_ms=None, times_ms=[], components_ms={})
    samples = obj.get("times", [])
    ok = (
        valid(obj.get("time"))
        and isinstance(samples, list)
        and len(samples) == 32
        and all(map(valid, samples))
    )
    matches = ok and math.isclose(
        statistics.fmean(samples), obj["time"], rel_tol=1e-5, abs_tol=1e-7
    )
    return dict(
        status="ok" if ok else "failed",
        time_ms=obj.get("time"),
        times_ms=samples,
        components_ms={k: obj.get(k) for k in COSTS},
        mean_agrees=matches,
    )


def ranking(source, family):
    loc = (
        source["tune_params_keys"].index("temporal_tiling_factor") if family == "hotspot" else None
    )
    choices = [k for k in source["cache"] if loc is None or k.split(",")[loc] == "2"]

    def priority(k):
        return hashlib.sha256(("atlas:v1:" + family + ":" + k).encode()).hexdigest()

    order = sorted(choices, key=priority)[:144]
    require(len(order) == 144, "incomplete domain")
    return order


def check(full, panel, keys):
    label = panel["device"] + "/" + panel["family"]
    require(full["device_name"] == panel["reported_name"], "device " + label)
    require(full["problem_size"] == panel["shape"], "shape " + label)
    require(full["tune_params_keys"] == panel["params"], "parameter order " + label)
    require(panel["keys"] == keys and len(panel["rows"]) == 144, "schedule list " + label)
    counts = collections.Counter()
    for key, reduced in zip(keys, panel["rows"], strict=True):
        raw = full["cache"].get(key)
        if raw is not None:
            identity = ",".join(str(raw[p]) for p in panel["params"])
            require(key == identity, "identity " + label + " " + key)
        expected = row_from_origin(raw)
        require(expected == reduced, "record " + label + " " + key)
        counts[expected["status"]] += 1
        counts["raw_repetitions"] += len(expected["times_ms"])
        if expected["status"] == "ok" and not expected["mean_agrees"]:
            counts["inconsistent_mean"] += 1
        if expected["status"] == "failed":
            counts["short_vector"] += len(expected["times_ms"]) == 7
            counts["stale_vector"] += len(expected["times_ms"]) == 32 and not valid(
                expected["time_ms"]
            )
    return dict(counts)


def audit(path, directory=ROOT / "traces/panels"):
    manifest = json.loads((ROOT / "protocols/hub.json").read_text())
    pins = manifest["blobs"]
    panels = {}
    for family in sorted(pins["A100"]):
        for device in ["A100", *sorted(set(pins) - {"A100"})]:
            filename = family + "_" + device + ".json.gz"
            origin = path / filename
            digest = subprocess.check_output(
                ["git", "hash-object", "--no-filters", str(origin)], text=True
            ).strip()
            panel = load(directory / filename)
            require(digest == pins[device][family] == panel["blob"], "blob " + filename)
            require(panel["family"] == family and panel["device"] == device, "identity " + filename)
            whole = load(origin)
            if device == "A100":
                keys = ranking(whole, family)
            counts = check(whole, panel, keys)
            del whole
            panels[filename] = counts
            print(filename, counts, flush=True)
    return dict(revision=manifest["revision"], checked=len(panels), panels=panels)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.raw)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
