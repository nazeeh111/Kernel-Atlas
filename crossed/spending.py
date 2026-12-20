"""Compare attainable quality at equal two-resource ceilings, with full costs retained."""

from __future__ import annotations

import argparse
import statistics as st
import tempfile
from collections import Counter
from pathlib import Path

from atlas.checks import equivalent
from atlas.core import ROOT, geomean, read, save
from atlas.metrics import numeric
from challenge.runs import chosen
from scripts import recount
from scripts.report import table
from stability.inputs import table as read_table

from . import frame as f
from .criteria import compare
from .reconfirm import verify_selection

OUT = ROOT / "results/matched-spending"
RULES = ("same_allowance", "half_of_fixed_agent")


def last_affordable(rows, worker_limit, token_limit):
    """Use only the two charges for selection. Never prefer a better early score."""
    if (
        not numeric(worker_limit)
        or worker_limit <= 0
        or type(token_limit) is not int
        or token_limit < 0
    ):
        raise ValueError("invalid resource ceiling")
    if tuple(r["checkpoint"] for r in rows) != f.CAPS:
        raise ValueError("incomplete or unordered search")
    result = None
    previous = (0.0, 0)
    for r in rows:
        t, n = r["gpu_seconds"], r["tokens"]
        if not numeric(t) or type(n) is not int or t <= 0 or t < previous[0] or n < previous[1]:
            raise ValueError("inconsistent cumulative charges")
        previous = t, n
        if t <= worker_limit and n <= token_limit:
            result = r
    a = result or dict(checkpoint=0, gpu_seconds=0.0, tokens=0, accepted=0, speed=1.0)
    final = rows[-1]
    return dict(
        checkpoint=a["checkpoint"],
        feasible=result is not None,
        worker_limit=worker_limit,
        token_limit=token_limit,
        affordable_s=a["gpu_seconds"],
        affordable_tokens=a["tokens"],
        attainable_speed=a["speed"],
        attainable_admissions=a["accepted"],
        measured_prefix_s=final["gpu_seconds"],
        total_logical_tokens=final["tokens"],
        later_worker_s=final["gpu_seconds"] - a["gpu_seconds"],
        later_tokens=final["tokens"] - a["tokens"],
    )


def data(folder):
    costs = {}
    for r in read_table(folder / "points.csv"):
        if r["archive"] != "available":
            continue
        key = r["profile"], int(r["seed"]), r["policy"], int(r["checkpoint"])
        if key in costs:
            raise ValueError("duplicate price")
        v = {k: int(r[k]) for k in ("tokens", "accepted", "attempts", "checkpoint")}
        v.update({k: float(r[k]) for k in ("speed", "gpu_seconds", "source_seconds")})
        if not numeric(v["speed"]) or v["speed"] <= 0 or not 0 <= v["accepted"] <= 24:
            raise ValueError("invalid quality")
        costs[key] = v
    if set(costs) != {(*cell, c) for cell in f.cells() for c in f.CAPS}:
        raise ValueError("incomplete price list")
    return costs


def analyze(prices, fixed):
    rows = []
    report = {}
    target = chosen().target_s
    tokens = 6 * recount.CONFIG["simulation"]["token_caps_per_family"][-1]
    if target != 283.0 or tokens != 6144 or fixed not in f.AGENTS:
        raise ValueError("different matched prices or comparator")
    for label in RULES:
        for p, s in f.DRAWS:
            b = prices[p, s, fixed, 16]
            if not b["tokens"] or b["source_seconds"]:
                raise ValueError("reference is not a metered control point")
            limit = (
                (target, tokens) if label == RULES[0] else (b["gpu_seconds"] / 2, b["tokens"] // 2)
            )
            a = prices[p, s, f.CANDIDATE, 16]
            for m in f.MODES:
                raw = [prices[p, s, m, c] for c in f.CAPS]
                selected = last_affordable(raw, *limit)
                if label == RULES[1] and m == f.CANDIDATE:
                    main = compare(a, b)
                    if (selected["checkpoint"] == 16) != (
                        main["half_time"] and main["half_tokens"]
                    ):
                        raise ValueError("different primary budget decision")
                rows.append(
                    dict(
                        rule=label,
                        profile=p,
                        seed=s,
                        policy=m,
                        control=fixed,
                        reference_speed=b["speed"],
                        reference_admissions=b["accepted"],
                        reference_worker_s=b["gpu_seconds"],
                        reference_tokens=b["tokens"],
                        quality_matched=selected["attainable_speed"] >= b["speed"]
                        and selected["attainable_admissions"] >= b["accepted"],
                        **selected,
                    )
                )

        def summarize(m):
            subset = [r for r in rows if r["rule"] == label and r["policy"] == m]
            if [(r["profile"], r["seed"]) for r in subset] != list(f.DRAWS):
                raise ValueError("selection coverage")
            cap = Counter(r["checkpoint"] for r in subset)
            return dict(
                prefixes={str(c): cap[c] for c in (0, *f.CAPS)},
                speed=geomean(r["attainable_speed"] for r in subset),
                admissions=sum(r["attainable_admissions"] for r in subset),
                selected_worker_s=st.fmean(r["affordable_s"] for r in subset),
                selected_tokens=st.fmean(r["affordable_tokens"] for r in subset),
                retained_full_worker_s=st.fmean(r["measured_prefix_s"] for r in subset),
                retained_full_tokens=st.fmean(r["total_logical_tokens"] for r in subset),
                quality_matches=sum(r["quality_matched"] for r in subset),
            )

        report[label] = {m: summarize(m) for m in f.MODES}
    return dict(
        scope="retrospective feasibility of saved prefixes, no controller or savings claim",
        reference=fixed,
        gpu_action="keep",
        archive="available",
        rules=report,
    ), rows


def build(dest):
    reference = verify_selection(f.OUT)
    summary, rows = analyze(data(f.OUT), reference)
    dest.mkdir(parents=True, exist_ok=False)
    table(dest / "points.csv", rows)
    save(dest / "summary.json", summary)
    return summary


def verify():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        folder = Path(tmp) / "recheck"
        result = build(folder)
        equivalent(result, read(OUT / "summary.json"))
        if (folder / "points.csv").read_bytes() != (OUT / "points.csv").read_bytes():
            raise ValueError("incorrect budget comparisons")
        return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, help="a new directory for tables")
    args = p.parse_args()
    report = build(args.out) if args.out else verify()
    for label, rows in report["rules"].items():
        print(label, rows[f.CANDIDATE])
