"""Reprice W7800 table lookups in benchmark invocations.

The numerator is a recorded component-time proxy, never an allocation meter.
One invocation is one archived benchmark call at the fixed work definition.
"""

from __future__ import annotations

import argparse
import math
import statistics as st
import sys
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from atlas.archive import FAMILIES, REFERENCES, incumbent, load_panel, time_ms
from atlas.checks import equivalent
from atlas.core import ROOT, save
from atlas.metrics import payback
from atlas.replay import BUDGETS, REPLAY_METHODS, judge, measurement, price
from scripts.report import table


def audit():
    source = load_panel(ROOT / "traces/replay/W7800.json.gz")
    panels = {f: load_panel(ROOT / "traces/panels" / f"{f}_W7800.json.gz") for f in FAMILIES}

    @lru_cache(maxsize=None, typed=True)
    def lookup(f, index):
        if f not in panels or type(index) is not int or not 0 <= index < len(panels[f]["rows"]):
            raise ValueError("outside the published panel")
        return measurement(panels[f], index)

    @lru_cache(maxsize=None, typed=True)
    def confirmation(f, index):
        return judge(panels[f], index)

    bank = {
        f: math.fsum(price(r)["trace_s"] for r in p["rows"][:REFERENCES]) for f, p in panels.items()
    }
    charges = []
    for family in FAMILIES:
        episode = source["episodes"][family]
        p = panels[family]
        ref = incumbent(p)
        if ref is None:
            raise ValueError("incomplete reference bank")
        base_ms = time_ms(p["rows"][ref], "score")
        equivalent(
            (ref, base_ms, bank[family]),
            (
                episode["incumbent"],
                episode["incumbent_score_ms"],
                episode["incumbent_setup_trace_s"],
            ),
        )
        for run in episode["runs"]:
            mode = run["mode"]
            design = "fixed" if mode == "fixed" else "adaptive"
            for point in run["results"]:
                probes = episode["calibration"][design][: point["probes"]]
                bought = probes + run["trials"][: point["trials"]]
                if len(bought) != point["charged_lookups"] or len(bought) > point["cap"]:
                    raise ValueError("invalid lookup count")
                for event in bought:
                    raw = lookup(event["family"], event["i"])
                    equivalent(raw, {k: event[k] for k in raw})
                search = math.fsum(e["trace_s"] for e in bought)
                if type(point["trace_s"]) not in (int, float):
                    raise ValueError("invalid recorded cost")
                equivalent(search, float(point["trace_s"]))
                seen = {family} | {e["family"] for e in bought}
                setup = math.fsum(bank[f] for f in sorted(seen))
                selected = point["offered"]
                if selected is not None and selected not in {
                    e["i"] for e in run["trials"][: point["trials"]]
                }:
                    raise ValueError("selection outside discovery prefix")
                result = confirmation(family, selected)
                equivalent(result, {k: point[k] for k in result})
                winner = ref if result["kept"] else selected
                score_ms = time_ms(p["rows"][winner], "score")
                equivalent(base_ms / score_ms, result["speed"])
                before, after = base_ms * 1000, score_ms * 1000
                warm = payback(search, before, after, not result["kept"])
                initial = payback(search + setup, before, after, not result["kept"])
                charges.append(
                    dict(
                        family=family,
                        policy=mode,
                        seed=run["seed"],
                        cap=point["cap"],
                        reference_index=ref,
                        proposed_index=selected,
                        selected_index=winner,
                        kept=result["kept"],
                        total_lookups=len(bought),
                        invalid=point["invalid"],
                        incumbent_us=before,
                        selected_us=after,
                        proxy_lookup_s=search,
                        required_banks_s=setup,
                        lookup_only_calls=warm["calls"],
                        including_banks_calls=initial["calls"],
                    )
                )
    return charges


def summaries(records):
    groups = []
    for name in FAMILIES:
        for mode in REPLAY_METHODS:
            for limit in BUDGETS:
                rows = [
                    r
                    for r in records
                    if (r["family"], r["policy"], r["cap"]) == (name, mode, limit)
                ]
                if not rows or len({r["seed"] for r in rows}) != len(rows):
                    raise ValueError("empty or duplicate seed")
                warm = [r["lookup_only_calls"] for r in rows if r["lookup_only_calls"] is not None]
                first = [
                    r["including_banks_calls"]
                    for r in rows
                    if r["including_banks_calls"] is not None
                ]
                groups.append(
                    dict(
                        family=name,
                        policy=mode,
                        cap=limit,
                        runs=len(rows),
                        finite=len(warm),
                        no_finite=len(rows) - len(warm),
                        median_if_finite=st.median(warm) if warm else None,
                        median_with_banks_if_finite=st.median(first) if first else None,
                    )
                )
    return groups


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    rows = audit()
    grouped = summaries(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    table(args.out / "archive-payback.csv", rows)
    save(
        args.out / "archive-payback.json",
        dict(
            units="benchmark invocations to repay recorded lookup components",
            generated_coverage=False,
            allocation_meter=False,
            groups=grouped,
        ),
    )
    print(len(rows), "entries", len(grouped), "summary points")
