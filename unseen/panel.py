"""Prepare identities and configuration support with all numeric values masked."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from atlas.core import ROOT, canonical, digest, read, save
from portability.archive import CAL, MASK, PANEL, decode, metadata

HERE = ROOT / "unseen"
DATA = ROOT / "traces/unseen"
DESIGN = read(HERE / "reservation.json")
KERNELS = tuple(DESIGN["operator_holdout"])
FAMILIES = {"dot": KERNELS[:2], "related": KERNELS[2:]}


def prepare(sections):
    base = read(PANEL)
    targets = {d["id"]: d for d in base["devices"] if d["group"] != "source"}
    # A stage with another kernel name from xdot is a separate table.
    previous = {r["kernel"] for r in base["catalogs"].values()}
    candidates = defaultdict(dict)
    for index, row in enumerate(sections):
        if any(value is not MASK for _, value in row["results"]):
            raise ValueError("timing visible")
        if row["kernel"] in previous:
            continue
        # Apply the original identity matcher to a new family by passing only
        # descriptor fields and a recognized placeholder for its family filter.
        profile = metadata(
            {"device": "", "device_vendor": "", **row, "kernel_family": CAL[0]}
        )
        if profile is None:
            continue
        v, _, g, arch, cu, mhz, name = profile
        key = digest(
            {"model": name, "vendor": v, "group": g, "arch": arch, "cu": cu, "mhz": mhz}
        )[:12]
        if key in targets:
            candidates[row["kernel"]].setdefault(key, index)
    available = {f: len(d) for f, d in candidates.items()}
    eligible = [f for f, n in available.items() if n * 5 >= 4 * len(targets)]
    if set(eligible) != set(KERNELS) or len(targets) != 65:
        raise ValueError(f"reservation mismatch: {available}")
    selected = set.intersection(*(set(candidates[f]) for f in eligible))
    rows = []
    for key, d in targets.items():
        if key not in selected:
            continue
        take = {f: candidates[f][key] for f in KERNELS}
        if set(take.values()) & set(d["sections"].values()):
            raise ValueError("previously seen operator")
        rows.append(dict(d, sections=take))
    catalogs = {}
    for f in KERNELS:
        common = None
        specs = set()
        for d in rows:
            row = sections[d["sections"][f]]
            specs.add(
                canonical(
                    {
                        "family": row["kernel_family"],
                        "fields": row["parameter_names"],
                        "args": {k: v for k, v in row.items() if k.startswith("arg_")},
                    }
                )
            )
            support = {
                k for k, n in Counter(k for k, _ in row["results"]).items() if n == 1
            }
            common = support if common is None else common & support
        if not common or len(common) < 4 or len(specs) != 1:
            raise ValueError(f"incompatible support for {f}")
        keys = sorted(common, key=lambda k: (digest(["atlas-operator-1", f, k]), k))
        catalogs[f] = dict(json.loads(specs.pop()), keys=keys)
    return {
        "reservation": digest(DESIGN),
        "available": available,
        "omitted": sorted(set(targets) - selected),
        "devices": rows,
        "groups": dict(Counter(d["group"] for d in rows)),
        "catalogs": catalogs,
    }


def extract(raw, panel):
    sections = decode(raw)
    if prepare(sections) != panel:
        raise ValueError("metadata changed")
    offsets = []
    start = 0
    for row in sections:
        offsets.append(start)
        start += len(row["results"])
    wanted = {}
    records = {}
    for d in panel["devices"]:
        i = d["id"]
        records[i] = {}
        for f in KERNELS:
            section = d["sections"][f]
            positions = {k: j for j, (k, _) in enumerate(sections[section]["results"])}
            keys = panel["catalogs"][f]["keys"]
            records[i][f] = [None] * len(keys)
            for j, key in enumerate(keys):
                pos = positions[key]
                wanted[offsets[section] + pos] = (i, f, j, key, section, pos)
    del sections
    sections = decode(raw, wanted)
    if sum(v is not MASK for r in sections for _, v in r["results"]) != len(wanted):
        raise ValueError("label outside the reservation")
    import math

    for i, f, j, key, section, pos in wanted.values():
        k, t = sections[section]["results"][pos]
        if k != key or t is MASK:
            raise ValueError("wrong label")
        records[i][f][j] = t if math.isfinite(t) and t > 0 else 0.0
    if any(None in t for r in records.values() for t in r.values()):
        raise ValueError("incomplete extraction")
    return {"panel": digest(panel), "values": len(wanted), "rows": records}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        raise ValueError("use an empty destination")
    design = prepare(decode(args.raw))
    save(args.out, design)
    print(
        design["available"],
        design["groups"],
        {f: len(v["keys"]) for f, v in design["catalogs"].items()},
    )
