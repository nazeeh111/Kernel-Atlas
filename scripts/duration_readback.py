"""Recover charges from the upstream object, keyed by the explorer's trial lists.

This reader only decodes the public panel sections and only charges settings
that each logged method bought. It does not import the duration estimator.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import sys
from collections import Counter
from functools import cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from atlas.core import ROOT, read
from scripts import measurements


def audit(database, path):
    raw = database.read_bytes()
    if (
        hashlib.sha256(raw).hexdigest()
        != read(ROOT / "portability/reservation.json")["sha256"]
    ):
        raise ValueError("archive identity")
    chunks = gzip.decompress(raw).split(b"\n    {\n")
    if len(chunks) != 10830:
        raise ValueError("unexpected archive structure")
    loc = {}
    for part in ("portability", "unseen"):
        meta = read(ROOT / part / "panel.json")
        for item in meta["devices"]:
            if item["group"] == "source":
                continue
            for op, section in item["sections"].items():
                cat = meta["catalogs"][op]
                loc[item["id"], op] = (section, cat["keys"], cat.get("kernel", op))
    anchors = read(ROOT / "traces/portability/training.json")["plans"]["probes"]
    @cache
    def section_for(i, operator):
        section, keys, kernel = loc[i, operator]
        src = chunks[section + 1].split(b"\n    }", 1)[0]
        block = json.loads(b"{" + src + b"}")
        if block["kernel"] != kernel or block["precision"] != "32":
            raise ValueError("wrong kernel")
        return keys, block["results"]

    @cache
    def recorded(i, operator, index):
        keys, results = section_for(i, operator)
        [t] = [value for key, value in results if key == keys[index]]
        if not (math.isfinite(t) and t > 0 and round(t * 1000) / 1000 == t):
            raise ValueError("bad measurement")
        return round(t * 1000)

    with path.open(newline="") as f:
        prices = list(csv.DictReader(f))
    index = {(r["regime"], int(r["cap"]), r["device"]): r for r in prices}
    if len(prices) != len(index) or len(prices) != 453:
        raise ValueError("incomplete prices")
    matched = []
    total = 0
    for mode, data in (
        measurements.read_panel(False) | measurements.read_panel(True)
    ).items():
        # Join the two GEMV implementations by manifest ID, never display name.
        ops = (
            read(ROOT / "unseen/reservation.json")["operator_holdout"]
            if mode == "additional"
            else read(ROOT / "portability/reservation.json")["score"]
        )
        if [measurements.TITLES[k] for k in ops] != data["operators"]:
            raise ValueError("out-of-order operator manifest")
        for j, cap in enumerate(data["caps"]):
            for d in data["devices"]:
                i = d["id"]
                r = index.pop((mode, cap, i))
                p = Counter(
                    {
                        op: sum(recorded(i, op, k) for k in cols)
                        for op, cols in anchors.items()
                    }
                )
                b = Counter()
                ref = displaced = 0
                observations = [0, 6]
                for op, pair in zip(ops, d["pairs"], strict=True):
                    sizes = [v[2][j][1] + 1 for v in pair]
                    for method, (view, bill) in enumerate(
                        zip(pair, (b, p), strict=True)
                    ):
                        ids = [v[0] for v in view[3][: sizes[method]]]
                        times = [recorded(i, op, k) for k in ids]
                        observations[method] += len(ids)
                        bill[op] += sum(times)
                        if method == 0:
                            ref += times[0]
                            displaced += sum(times[sizes[1] :])
                if observations != [cap, cap]:
                    raise ValueError("missing trial")
                total += sum(observations)
                a = sum(p[name] for name in anchors)
                parts = {
                    "incumbents": ref,
                    "six_probes": a,
                    "six_displaced": displaced,
                    "direct_prefix": b.total() - ref - displaced,
                    "probe_prefix": p.total() - ref - a,
                    "direct_total": b.total(),
                    "probe_total": p.total(),
                }
                if any(int(r[k]) != v for k, v in parts.items()):
                    raise ValueError("different price from raw observation")
                gap = b.total() - 2 * p.total()
                limit = r["max_extra_ticks_per_read_for_half"]
                if (gap < 0) != (limit == "") or (
                    gap >= 0 and int(limit) != gap // cap
                ):
                    raise ValueError("different maximum overhead")
                pair = measurements.profile(d, j, cap)
                if (
                    cap == 24
                    and gap >= 0
                    and pair["probes_speed"] >= pair["hardware_speed"]
                    and pair["probes_admissions"] >= pair["hardware_admissions"]
                ):
                    matched.append(
                        {
                            "regime": mode,
                            "id": i,
                            "model": d["model"],
                            "direct_ticks": dict(b),
                            "probe_ticks": dict(p),
                            "max_extra_ticks_per_read_for_half": gap // cap,
                            "ticks_to_spare_before_overhead": gap,
                        }
                    )
    if index:
        raise ValueError("orphaned prices")
    return {
        "comparisons": len(prices),
        "charged": total,
        "distinct_values": recorded.cache_info().misses,
        "source": hashlib.sha256(raw).hexdigest(),
        "quality_and_half_at_24": matched,
        "allocation_gpu_hours": None,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument(
        "--table", type=Path, default=ROOT / "results/diagnostics/duration.csv"
    )
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    x = audit(args.raw, args.table)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(x, sort_keys=True, indent=2) + "\n")
    print(x)
