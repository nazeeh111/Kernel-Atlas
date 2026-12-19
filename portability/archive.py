"""Extract one disjoint view of the pinned CLBlast archive.

The archive is a single public JSON file. In the metadata pass discard every
number at the JSON decoder. All parameters and metadata we use are strings.
Subsequent passes convert ONLY numeric tokens in the requested allowlist.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from atlas.core import ROOT, atomic, canonical, digest, file_hash, read, save

HERE = ROOT / "portability"
BASE = ROOT / "traces" / "portability"
R = read(HERE / "reservation.json")
CAL = tuple(R["calibration"])
TASKS = tuple(R["score"])
ALL = CAL + TASKS
PANEL = HERE / "panel.json"
SOURCE = BASE / "source.json.gz"
MASK = object()


def put(path, data):
    payload = canonical(data).encode()
    atomic(path, gzip.compress(payload, compresslevel=6, mtime=0))


def get(path):
    return json.loads(gzip.decompress(Path(path).read_bytes()))


def decode(raw, keep=()):
    if file_hash(raw) != R["sha256"]:
        raise ValueError("expected the pinned compressed object")
    data = Path(raw).read_bytes()
    blob = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
    if blob != R["blob"]:
        raise ValueError("different upstream blob")
    counter = 0

    def numeric(token):
        nonlocal counter
        i = counter
        counter += 1
        if i not in keep:
            return MASK
        return float(token)

    db = json.loads(
        gzip.decompress(data),
        parse_float=numeric,
        parse_int=numeric,
        parse_constant=numeric,
    )
    sections = db["sections"]
    if sum(len(d["results"]) for d in sections) != counter:
        raise ValueError("numeric field outside the expected layout")
    return sections


def metadata(r):
    if (
        r.get("device_type", r.get("clblast_device_type")) != "GPU"
        or r.get("precision") != "32"
    ):
        return None
    f = r["kernel_family"]
    if f not in ALL:
        return None
    v = r.get("clblast_device_vendor", r["device_vendor"]).title()
    arch = r.get("clblast_device_architecture", "")
    model = r.get("clblast_device_name", r["device"]).strip()
    match = re.search(r"Adreno\(TM\) (\w+)$", arch)
    if v == "Qualcomm" and match:
        model = "Adreno " + match[1]
    if re.search(
        r"(?:V100|GV100|Volta|Xavier|Titan V|H100|H200|GH200|Hopper)",
        model,
        re.IGNORECASE,
    ):
        return None
    if v == "Nvidia":
        if arch.startswith(("SM7.5", "SM8.", "SM12.")):
            group = "source"
        elif re.fullmatch(r"SM[2-6]\.\d+", arch):
            group = R["targets"][0]
        else:
            return None
    elif v == "Amd":
        group = (
            "source"
            if arch.startswith(("gfx10", "gfx11", "gfx12"))
            else R["targets"][1]
        )
    else:
        group = v
    if group != "source" and group not in R["targets"]:
        raise ValueError("unregistered target")
    # Collapse alternate spellings, casing, and driver suffixes. Identity is
    # a named profile, never a count of independently authenticated chips.
    identity = re.sub(
        "[^a-z0-9]+", "", model.lower().split(" (radeonsi,")[0].replace("(tm)", "")
    )
    return (
        v,
        identity,
        group,
        arch,
        int(r["device_compute_units"]),
        int(r["device_core_clock"]),
        model,
    )


def design(sections):
    profiles = defaultdict(lambda: defaultdict(list))
    offsets = []
    total = 0
    for i, r in enumerate(sections):
        offsets.append(total)
        total += len(r["results"])
        if any(y is not MASK for _, y in r["results"]):
            raise ValueError("timing visible in split construction")
        m = metadata(r)
        if m:
            profiles[m][r["kernel_family"]].append(i)
    complete = {m: p for m, p in profiles.items() if set(p) == set(ALL)}
    names = defaultdict(list)
    for m in complete:
        names[m[:2]].append(m)
    devices = []
    collisions = []
    for name, items in sorted(names.items()):
        if len({"source" if m[2] == "source" else "target" for m in items}) > 1:
            collisions.append(list(name))
            continue
        # Deterministic single profile and single section per operator.
        v, _, group, arch, cu, mhz, model = m = min(items)
        row = {
            "model": model,
            "group": group,
            "arch": arch,
            "vendor": v,
            "cu": cu,
            "mhz": mhz,
        }
        row["id"] = digest(row)[:12]
        row["sections"] = {f: min(complete[m][f]) for f in ALL}
        devices.append(row)
    if len({d["id"] for d in devices}) != len(devices):
        raise ValueError("ambiguous profile")
    catalogs = {}
    for f in ALL:
        common = None
        schemas = set()
        for d in devices:
            i = d["sections"][f]
            r = sections[i]
            schemas.add(
                canonical(
                    {
                        "kernel": r["kernel"],
                        "fields": r["parameter_names"],
                        "args": {k: v for k, v in r.items() if k.startswith("arg_")},
                    }
                )
            )
            # Duplicate settings have ambiguous provenance. Exclude from all devices.
            counts = Counter(k for k, _ in r["results"])
            support = {k for k, n in counts.items() if n == 1}
            common = support if common is None else common & support
        if len(schemas) != 1 or len(common) < 9:
            raise ValueError(f"incompatible panel for {f}")
        settings = sorted(common, key=lambda k: (digest(["atlas-portable-1", f, k]), k))
        catalogs[f] = dict(**json.loads(schemas.pop()), keys=settings)
    counts = dict(Counter(d["group"] for d in devices))
    if set(counts) != {"source", *R["targets"]}:
        raise ValueError("declared stratum missing")
    return {
        "reservation": digest(R),
        "devices": devices,
        "catalogs": catalogs,
        "groups": counts,
        "numeric_fields": total,
        "complete_profiles": len(complete),
        "overlap_excluded": collisions,
    }


def selection(panel, phase, plans=None):
    if phase not in ("source", "calibration", "test"):
        raise ValueError("unknown phase")
    selected = {}
    for d in panel["devices"]:
        i = d["id"]
        if (d["group"] == "source") != (phase == "source"):
            continue
        if phase == "calibration":
            selected[i] = {
                f: sorted({j for p in plans.values() for j in p[f]}) for f in CAL
            }
        else:
            selected[i] = {
                f: list(range(len(panel["catalogs"][f]["keys"])))
                for f in (ALL if phase == "source" else TASKS)
            }
    return selected


def extract(raw, panel, phase, plans=None):
    selected = selection(panel, phase, plans)
    sections = decode(raw)
    if design(sections) != panel:
        raise ValueError("metadata changed")
    starts = []
    n = 0
    for r in sections:
        starts.append(n)
        n += len(r["results"])
    keep = {}
    rows = {}
    for d in panel["devices"]:
        i = d["id"]
        if i not in selected:
            continue
        rows[i] = {}
        for f, slots in selected[i].items():
            idx = d["sections"][f]
            entries = sections[idx]["results"]
            lookup = {key: j for j, (key, _) in enumerate(entries)}
            keys = panel["catalogs"][f]["keys"]
            rows[i][f] = [None] * len(keys)
            for j in slots:
                pos = lookup[keys[j]]
                offset = starts[idx] + pos
                if offset in keep:
                    raise ValueError("double assignment")
                keep[offset] = (idx, pos, i, f, j)
    del sections, entries
    sections = decode(raw, keep)
    for idx, pos, i, f, j in keep.values():
        key, time = sections[idx]["results"][pos]
        if key != panel["catalogs"][f]["keys"][j] or time is MASK:
            raise ValueError("wrong setting")
        rows[i][f][j] = time if math.isfinite(time) and time > 0 else 0.0
    if sum(t is not MASK for s in sections for _, t in s["results"]) != len(keep):
        raise ValueError("unselected label read")
    return {
        "phase": phase,
        "panel": digest(panel),
        "observations": len(keep),
        "rows": rows,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--source", action="store_true")
    a = p.parse_args()
    if a.out.exists():
        raise ValueError("use a fresh export path")
    if a.source:
        panel = read(PANEL)
        data = extract(a.raw, panel, "source")
        put(a.out, data)
        print(data["observations"], "source measurements")
    else:
        panel = design(decode(a.raw))
        save(a.out, panel)
        print(
            panel["groups"],
            panel["complete_profiles"],
            panel["overlap_excluded"],
            {f: len(v["keys"]) for f, v in panel["catalogs"].items()},
        )
