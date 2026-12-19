"""Recheck score reuse and quantify sensitivity to the archived operator mix."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from atlas.core import ROOT, digest, save


def score_checks():
    blocks = defaultdict(dict)
    policies = set()
    count = 0
    for path in sorted((ROOT / "traces/test").glob("*.json.gz")):
        data = json.loads(gzip.decompress(path.read_bytes()))
        policies.add(data["policy"])
        for family in data["families"]:
            for task in family["tasks"]:
                for c in task["confirmations"]:
                    count += 1
                    m = {}
                    for k, values in c["score_us"].items():
                        if len(values) != 41 or any(
                            not math.isfinite(v) or v <= 0 for v in values
                        ):
                            raise ValueError("bad score block")
                        m[k] = st.median(values)
                    speed = min(m["compiled"], m["vendor"]) / m["generated"]
                    if speed != c["speed"]:
                        raise ValueError("ratio of medians")
                    key = (data["device"], data["seed"], c["task"], c["code"])
                    by_cap = blocks[key]
                    fingerprint = digest(
                        [c["score_us"], *[e["timing_us"] for e in c["checks"]]]
                    )
                    score_id = digest(c["score_us"])
                    cap = c["checkpoint"]
                    if cap in by_cap:
                        if fingerprint != by_cap[cap]["full"]:
                            raise ValueError("same key, different draws")
                    else:
                        if any(row["score"] == score_id for row in by_cap.values()):
                            raise ValueError("draw reused across checkpoints")
                        by_cap[cap] = {
                            "full": fingerprint,
                            "score": score_id,
                            "ratio": speed,
                            "policies": [],
                        }
                    by_cap[cap]["policies"].append(data["policy"])
    if len(policies) != 13 or count == 0:
        raise ValueError("wrong primary simulations")
    distinct = sum(map(len, blocks.values()))
    witness = next(
        key
        for key, caps in blocks.items()
        if len(caps) == 3 and min(len(r["policies"]) for r in caps.values()) > 1
    )
    return {
        "policies": len(policies),
        "confirmations": count,
        "unique_task_code": len(blocks),
        "unique_task_code_cap": distinct,
        "same_key_reuses": count - distinct,
        "across_caps": sum(len(caps) > 1 for caps in blocks.values()),
        "example": {
            "key": list(witness),
            "by_cap": {str(k): v for k, v in blocks[witness].items()},
        },
    }


def rows(path):
    with (ROOT / "results" / path).open(newline="") as f:
        return list(csv.DictReader(f))


def summarize(data):
    prior = st.fmean(r["hardware"] for r in data)
    probed = st.fmean(r["probes"] for r in data)
    full = st.fmean(r["equal_lookups"] for r in data)
    free = st.fmean(r["three_local_each"] for r in data)
    if full > free + 1e-12:
        raise ValueError("nonmonotone gain on adding a proposal")
    return {
        "pairs": len(data),
        "mae_direct": prior,
        "mae_probes": probed,
        "relative_drop": 1 - probed / prior,
        "matched_budget_ratio": math.exp(full),
        "free_calibration_ratio": math.exp(free),
        # Uniformly drop the final proposal on a fraction q of tasks.
        # q=0 is a free probe bundle, q=1 charges the full six lookups.
        "break_even_lookups": (
            6.0 if full >= 0 else 6 * free / (free - full) if free >= 0 else None
        ),
    }


def effects(mode):
    paths = {
        (r["device"], r["op"]): r
        for r in rows("attribution/decomposition.csv")
        if r["regime"] == mode
    }
    data = {}
    for r in rows("portability/errors.csv"):
        if r["regime"] != mode or r["method"] not in ("hardware", "probes"):
            continue
        k = (r["device"], r["op"])
        p = paths[k]
        row = data.setdefault(
            k,
            {
                "op": r["op"],
                "group": r["group"],
                "equal_lookups": float(p["equal_lookups"]),
                "three_local_each": float(p["three_local_each"]),
            },
        )
        if (
            r["group"] != p["group"]
            or r["method"] in row
            or r["valid"] != r["settings"]
        ):
            raise ValueError("inconsistent paired record")
        row[r["method"]] = float(r["mae"])
    devices = {a for a, _ in data}
    ops = sorted({b for _, b in data})
    if (
        len(ops) != 6
        or len(devices) != 65
        or len(data) != 390
        or set(data) != set(paths)
    ):
        raise ValueError("incomplete experiment")
    all_rows = list(data.values())
    whole = summarize(all_rows)
    by_op = {}
    for op in ops:
        part = summarize([r for r in all_rows if r["op"] == op])
        part["signed_share_of_drop"] = (part["mae_direct"] - part["mae_probes"]) / (
            6 * (whole["mae_direct"] - whole["mae_probes"])
        )
        by_op[op] = part
    averaged = []
    for g in sorted({r["group"] for r in all_rows}):
        within = [r for r in all_rows if r["group"] == g]
        averaged.append(
            {
                k: st.fmean(r[k] for r in within)
                for k in ("hardware", "probes", "equal_lookups", "three_local_each")
            }
        )
    return {
        "all": whole,
        "by_operator": by_op,
        "omit_one": {
            op: summarize([r for r in all_rows if r["op"] != op]) for op in ops
        },
        "weight_groups_equally": summarize(averaged),
    }


def run():
    return {
        "scope": "post hoc score-key and mix diagnostics, no additional search",
        "scoring": score_checks(),
        "familiar": effects("familiar"),
        "withheld": effects("withheld"),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    result = run()
    save(args.out, result)
    print(result["scoring"]["example"])
    for mode in ("familiar", "withheld"):
        print(
            mode,
            result[mode]["all"],
            result[mode]["omit_one"]["xger"],
            result[mode]["weight_groups_equally"],
        )
