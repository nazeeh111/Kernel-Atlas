"""Read whole JSON cache objects including indented multi-line measurement rows.

This end-to-end importer uses the frozen Git blobs, source keys and per-record
validator. No search, selection, metrics or cost parameters are overridden.
"""

import argparse
import gzip
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from atlas.archive import (
    FAMILIES,
    HUB,
    PROFILES,
    check_blob,
    load_panel,
    load_record,
    store_panel,
)
from atlas.core import ROOT, canonical, digest, save
from atlas.freeze import verify


def unique(fields):
    obj = dict(fields)
    if len(obj) != len(fields):
        raise ValueError("duplicate JSON key")
    return obj


def parse(path, device, family, catalog):
    sha = HUB["blobs"][device][family]
    check_blob(path, sha)
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        meta = json.load(stream, object_pairs_hook=unique)
    raw = meta.pop("cache")
    if catalog["shape"] != meta["problem_size"] or catalog["params"] != meta["tune_params_keys"]:
        raise ValueError("workload or keys changed")
    keys = catalog["keys"]
    services = []
    for key in keys:
        if key not in raw:
            row = dict(status="absent", times_ms=[], time_ms=None, components_ms={})
        else:
            row = load_record(json.dumps(raw[key]), key, meta)
        services.append(row)
    return dict(
        device=device,
        reported_name=meta["device_name"],
        family=family,
        blob=sha,
        params=meta["tune_params_keys"],
        shape=meta["problem_size"],
        keys=keys,
        rows=services,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--out", type=Path, default=ROOT / "scratch/imported")
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--target", action="store_true", help="read the locked W7800 replay panel")
    p.add_argument("--compare", action="store_true", help="require exact equality to bundled data")
    p.add_argument("--receipt", type=Path)
    a = p.parse_args()
    lock = verify()
    a.raw.mkdir(exist_ok=True, parents=True)
    devices = (
        [PROFILES["target_replay"]] if a.target else [*PROFILES["source"], PROFILES["validation"]]
    )
    pins = {}
    panel_path = ROOT / "traces/panels"
    for family in FAMILIES:
        catalog = load_panel(panel_path / f"{family}_A100.json.gz")
        for device in devices:
            name = f"{family}_{device}.json.gz"
            raw = a.raw / name
            if a.fetch and not raw.exists():
                url = (
                    f"https://raw.githubusercontent.com/AutoTuningAssociation/benchmark_hub/"
                    f"{HUB['revision']}/cachefiles/{family}_milo/{device}.json.gz"
                )
                temp = raw.with_suffix(".part")
                subprocess.run(["curl", "--retry", "3", "-fsSL", "-o", str(temp), url], check=True)
                check_blob(temp, HUB["blobs"][device][family])
                temp.replace(raw)
            record = parse(raw, device, family, catalog)
            if a.compare and canonical(record) != canonical(load_panel(panel_path / name)):
                raise ValueError("different observations in " + name)
            if (a.out / name).resolve() == (panel_path / name).resolve() and (
                panel_path / name
            ).exists():
                if digest(record) != digest(load_panel(panel_path / name)):
                    raise ValueError("existing panel contents differ")
            else:
                store_panel(a.out / name, record)
            pins[name] = digest(record)
            print(name, sum(r["status"] == "ok" for r in record["rows"]), "complete", flush=True)
    if a.receipt:
        save(a.receipt, dict(protocol=lock["root"], same_as_bundle=a.compare, panels=pins))


if __name__ == "__main__":
    main()
