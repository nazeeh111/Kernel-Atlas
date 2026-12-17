"""Obtain and validate the nine pinned tables. All panel keys come from the sources."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import re
import statistics
import subprocess
from collections import Counter
from pathlib import Path
from urllib.parse import quote

from atlas.archive import COMPONENTS, check_blob, load_panel, store_panel
from atlas.core import ROOT, read
from atlas.metrics import numeric
from atlas.replay import price
from scripts.import_panel import unique

HERE = ROOT / "replication"
RES = read(HERE / "reservation.json")
BASE = ROOT / "traces/replication"
SOURCES = tuple(RES["sources"])
TARGET = RES["target"]
FAMILIES = ("gemm", "convolution", "pnpoly")
REPORTED = {
    "RTX_3060_laptop": "rtx3060laptop",
    "RTX_3090": "rtx3090",
    "RTX_2080_Ti": "rtx2080ti",
}
PANELS = 16
BANK = 16
POOL = 32
SCORE = 128
START = BANK + POOL
PER = START + SCORE
TOTAL = PANELS * PER
CUT = 5


def obtain(folder, device, family, fetch):
    record = RES["files"][device][family]
    path = folder / f"{family}_{device}.json.gz"
    if not path.is_file() and fetch:
        folder.mkdir(parents=True, exist_ok=True)
        url = f"https://raw.githubusercontent.com/{RES['repository']}/{RES['revision']}/" + quote(
            record["path"]
        )
        temp = path.with_suffix(".part")
        subprocess.run(
            ["curl", "-fsSL", "--max-time", "240", "--retry", "3", "-o", str(temp), url], check=True
        )
        check_blob(temp, record["blob"])
        temp.replace(path)
    if path.stat().st_size != record["bytes"]:
        raise ValueError("wrong compressed file size")
    check_blob(path, record["blob"])
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        data = json.load(stream, object_pairs_hook=unique)
    name = re.sub("[^a-z0-9]", "", data["device_name"].lower())
    if name not in {
        prefix + REPORTED[device] + suffix
        for prefix in ("", "nvidia", "geforce", "nvidiageforce")
        for suffix in ("", "gpu")
    }:
        raise ValueError("unrecognized model name " + name)
    if data.get("objective", "time") != "time":
        raise ValueError("unexpected objective")
    return data


def columns(data, reference=None):
    fields = list(data["tune_params_keys"])
    if len(set(fields)) != len(fields):
        raise ValueError("duplicate field")
    if reference is not None:
        if set(fields) != set(reference["params"]):
            raise ValueError("parameter mismatch")
        fields = reference["params"]
    meta = dict(params=fields, kernel=data["kernel_name"], shape=data["problem_size"])
    if reference and any(reference[k] != v for k, v in meta.items()):
        raise ValueError("kernel or shape mismatch")
    rows = {}
    for k, r in data["cache"].items():
        if any(type(r[j]) is not int for j in fields):
            raise ValueError("nonintegral schedule argument")
        if k != ",".join(str(r[j]) for j in data["tune_params_keys"]):
            raise ValueError("configuration ID and named fields disagree")
        normalized = ",".join(str(r[j]) for j in fields)
        if normalized in rows:
            raise ValueError("duplicate schedule")
        rows[normalized] = r
    return meta, rows


def keys_from(family, sources):
    keys = set.intersection(*(set(r) for r in sources))
    if len(keys) < TOTAL:
        raise ValueError("not enough common source keys")

    def priority(key):
        return hashlib.sha256(f"atlas:disjoint-v1:{family}:{key}".encode()).digest()

    return sorted(keys, key=priority)[:TOTAL]


def positive(v):
    return numeric(v) and v > 0


def reduce_row(r):
    if r is None:
        return dict(time_ms=None, times_ms=[], components_ms={}, status="absent", agrees=False)
    t = r.get("time")
    xs = r.get("times") or []
    if not isinstance(xs, list):
        raise ValueError("bad repetitions")
    ok = positive(t) and len(xs) >= 10 and all(positive(x) for x in xs)
    return dict(
        time_ms=t,
        times_ms=xs,
        components_ms={k: r.get(k) for k in COMPONENTS},
        status="ok" if ok else "failed",
        agrees=ok and math.isclose(t, statistics.fmean(xs), rel_tol=1e-5, abs_tol=1e-7),
    )


def materialize(raw, dev, family, keys, meta, rows):
    if family == "gemm" and {k.split(",")[meta["params"].index("PRECISION")] for k in keys} != {
        "32"
    }:
        raise ValueError("different precision")
    reduced = [reduce_row(rows.get(k)) for k in keys]
    if family == "convolution":
        for field in ("filter_width", "filter_height"):
            if {k.split(",")[meta["params"].index(field)] for k in keys} != {"15"}:
                raise ValueError("convolution filter changed")
    return dict(
        **meta,
        device=dev,
        family=family,
        reported_name=raw["device_name"],
        blob=RES["files"][dev][family]["blob"],
        available=len(rows),
        keys=keys,
        rows=reduced,
    )


def audit(table):
    rows = table["rows"]
    count = Counter(r["status"] for r in rows)
    charges = [price(r) for r in rows]
    return dict(
        family=table["family"],
        device=table["device"],
        available=table["available"],
        sampled=len(rows),
        valid=count["ok"],
        failed=count["failed"],
        absent=count["absent"],
        repetitions=sum(len(r["times_ms"]) for r in rows),
        mean_disagreements=sum(r["status"] == "ok" and not r["agrees"] for r in rows),
        lookup_s=math.fsum(p["trace_s"] for p in charges),
        imputed=sum(p["imputed"] for p in charges),
    )


def checked(table, dev, family, reference=None):
    expected = RES["files"][dev][family]
    if table["device"] != dev or table["family"] != family or table["blob"] != expected["blob"]:
        raise ValueError("wrong table identity")
    if (
        len(set(table["keys"])) != TOTAL
        or len(table["keys"]) != TOTAL
        or len(table["rows"]) != TOTAL
    ):
        raise ValueError("wrong number of keys")
    if reference is not None and any(
        table[k] != reference[k] for k in ("keys", "params", "shape", "kernel")
    ):
        raise ValueError("changing the estimand")
    for r in table["rows"]:
        inp = (
            None
            if r["status"] == "absent"
            else dict(time=r["time_ms"], times=r["times_ms"], **r["components_ms"])
        )
        if reduce_row(inp) != r:
            raise ValueError("altered row")
    return table


def name(folder, dev, family):
    return folder / f"{family}_{dev}.json.gz"


def catalog(folder=BASE / "sources"):
    tables = {}
    for fam in FAMILIES:
        for dev in SOURCES:
            tables[dev, fam] = checked(
                load_panel(name(folder, dev, fam)), dev, fam, tables.get((SOURCES[0], fam))
            )
    return tables


def exact_copy(path, panel):
    if load_panel(path) != panel:
        raise ValueError("reimport differs from stored panel")


def extract(folder, out, *, fetch=False, target=False, compare=False, forecasts=BASE / "forecasts"):
    if target:
        from replication.study import verify_manifest

        verify_manifest(forecasts)

    def persist(panel):
        path = name(out, panel["device"], panel["family"])
        if path.exists() or compare:
            exact_copy(path, panel)
        else:
            store_panel(path, panel)
        print(audit(panel), flush=True)

    for fam in FAMILIES:
        if target:
            ref = load_panel(name(BASE / "sources", SOURCES[0], fam))
            raw = obtain(folder, TARGET, fam, fetch)
            meta, rows = columns(raw, ref)
            persist(materialize(raw, TARGET, fam, ref["keys"], meta, rows))
        else:
            raw = {dev: obtain(folder, dev, fam, fetch) for dev in SOURCES}
            cols, a = columns(raw[SOURCES[0]])
            _, b = columns(raw[SOURCES[1]], cols)
            keys = keys_from(fam, [a, b])
            for dev, recs in zip(SOURCES, (a, b), strict=True):
                persist(materialize(raw[dev], dev, fam, keys, cols, recs))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--target", action="store_true")
    p.add_argument("--compare", action="store_true")
    arg = p.parse_args()
    extract(arg.raw, arg.out, fetch=arg.fetch, target=arg.target, compare=arg.compare)
