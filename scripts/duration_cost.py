"""Reprice two fixed search portfolios with the duration of each purchased setting.

One tick is 0.001 of an archive time unit. These prices do not measure worker
occupancy, compile times, allocation or tokens. No timing affects a new decision.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
from collections import defaultdict
from decimal import Decimal
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "traces"
RESULTS = ROOT / "results"
POLICIES = ("hardware", "probes")


def load(path):
    if path.suffix == ".gz":
        with gzip.open(path) as f:
            return json.load(f, parse_float=Decimal)
    return json.loads(path.read_bytes())


def table(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def tick(x):
    if isinstance(x, bool) or not isinstance(x, (Decimal, int)):
        raise TypeError("unknown duration")
    v = Decimal(x) * 1000
    if not v.is_finite() or v <= 0 or v != int(v):
        raise ValueError("invalid recorded duration")
    return int(v)


def paid(times, keys):
    if (
        len(set(keys)) != len(keys)
        or not keys
        or not all(type(k) is int and 0 <= k < len(times) for k in keys)
    ):
        raise ValueError("missing, duplicate or invalid setting")
    return [tick(times[k]) for k in keys]


def terminal(record, observations, keys):
    t = paid(observations, keys)
    j = t.index(min(t))
    if float(observations[keys[0]]) / float(observations[keys[j]]) < 1.03:
        j = 0
    if (
        int(record["failed"]) != 0
        or keys[0] != int(record["reference"])
        or keys[j] != int(record.get("chosen", record.get("selected")))
        or not math.isclose(t[0] / t[j], float(record["speed"]), rel_tol=1e-12)
        or str(j > 0) != record["admitted"]
    ):
        raise ValueError("changed portfolio or selection")
    return t, t[j]


def accumulate(panel):
    extra = panel == "unseen"
    book = load(RAW / panel / "predictions.json.gz")
    calls = book["portfolios"]
    cal = load(RAW / "portability/calibration.json.gz")["rows"]
    plan = load(RAW / "portability/training.json")["plans"]["probes"]
    if extra and book["plans"]["probes"] != plan:
        raise ValueError("different calibration settings")
    data = load(RAW / panel / ("observed.json.gz" if extra else "test.json.gz"))["rows"]
    if set(data) - cal.keys() or sum(map(len, plan.values())) != 6:
        raise ValueError("incomplete calibration")
    slots = defaultdict(dict)
    for r in table(RESULTS / panel / "decisions.csv"):
        if r["rule"] not in POLICIES:
            continue
        d = r["id"] if extra else r["device"]
        mode = r.get("regime", "additional")
        op = r["kernel"] if extra else r["op"]
        cap = int(r.get("cap", 16))
        key = (mode, cap, d)
        idx = (op, r["rule"])
        if idx in slots[key]:
            raise ValueError("duplicate row")
        slots[key][idx] = r
    if len(slots) != (63 if extra else 390):
        raise ValueError("missing scenario")
    for (mode, cap, d), choices in slots.items():
        ops = sorted(data[d])
        scenario = calls[d] if extra else calls[mode][d]
        if len(choices) != 2 * len(ops) or len(ops) != (5 if extra else 6):
            raise ValueError("incomplete decision")
        anchors = sum(sum(paid(cal[d][op], plan[op])) for op in plan)
        base = plus = 0
        local = dict.fromkeys(POLICIES, 0)
        counts = dict.fromkeys(POLICIES, 0)
        chosen = {k: [] for k in POLICIES}
        gains = dict.fromkeys(POLICIES, 0)
        for op in ops:
            ref = scenario["reference"][op] if extra else scenario[op]["reference"]
            base += tick(data[d][op][ref])
            for rule in POLICIES:
                r = choices[(op, rule)]
                if extra:
                    n = 1 if rule == "probes" else 2 + (scenario["extra"][rule] == op)
                    ids = scenario["order"][rule][op][:n]
                    if (
                        list(map(int, r["trials"].split())) != ids
                        or int(r["purchases"]) != n + 1
                    ):
                        raise ValueError("changed order")
                    common = 1
                else:
                    common = cap // 6 - 2
                    n = common + (rule == "hardware")
                    ids = scenario[op]["order"][rule][:n]
                    if int(r["proposals"]) != n:
                        raise ValueError("wrong trial count")
                times, win = terminal(r, data[d][op], [ref, *ids])
                counts[rule] += len(times)
                local[rule] += sum(times[1:])
                chosen[rule].append(win)
                gains[rule] += win < times[0]
                if rule == "hardware":
                    plus += sum(times[1 + common :])
        if counts != {"hardware": cap, "probes": cap - 6} or plus <= 0:
            raise ValueError("unbalanced lookup bill")
        p = base + local["probes"] + anchors
        b = base + local["hardware"]
        # Exact product comparison. Both suites have the same references.
        direct, probe = [math.prod(chosen[m]) for m in POLICIES]
        performance = direct >= probe and gains["probes"] >= gains["hardware"]
        yield {
            "regime": mode,
            "cap": cap,
            "device": d,
            "tasks": len(ops),
            "incumbents": base,
            "six_probes": anchors,
            "six_displaced": plus,
            "direct_prefix": local["hardware"] - plus,
            "probe_prefix": local["probes"],
            "direct_total": b,
            "probe_total": p,
            "max_extra_ticks_per_read_for_half": (b - 2 * p) // cap
            if b >= 2 * p
            else None,
            "speed_ratio": (direct / probe) ** (1 / len(ops)),
            "admission_difference": gains["probes"] - gains["hardware"],
            "matches_both": performance,
        }


def stats(group, overhead):
    def price(r, method):
        # Multiply both sides by task count to keep comparisons exact.
        return r[method + "_total"] * r["tasks"] + overhead * r["cap"] * r["incumbents"]

    def halves(r):
        return 2 * price(r, "probe") <= price(r, "direct")

    ratios = [price(r, "probe") / price(r, "direct") for r in group]
    return {
        "median_price_ratio": median(ratios),
        "geomean_price_ratio": math.exp(math.fsum(map(math.log, ratios)) / len(ratios)),
        "cheaper": sum(v < 1 for v in ratios),
        "half": sum(map(halves, group)),
        "half_with_speed_and_admissions": sum(
            halves(r) and r["matches_both"] for r in group
        ),
    }


def calculate():
    by = defaultdict(list)
    scenarios = []
    for panel in ("portability", "unseen"):
        scenarios.extend(accumulate(panel))
    view = {
        (r["regime"], int(r["cap"]), r["device"]): r
        for r in table(RESULTS / "diagnostics/profile-outcomes.csv")
    }
    for r in scenarios:
        key = r["regime"], r["cap"]
        prev = view.pop((*key, r["device"]))
        if not math.isclose(
            r["speed_ratio"],
            float(prev["probes_speed"]) / float(prev["hardware_speed"]),
            rel_tol=1e-12,
        ) or r["admission_difference"] != int(prev["probes_admissions"]) - int(
            prev["hardware_admissions"]
        ):
            raise ValueError("different quality")
        by[key].append(r)
    if view:
        raise ValueError("missing price")
    details = {}
    for (mode, cap), group in by.items():
        details[f"{mode}-{cap}"] = {
            "profiles": len(group),
            "anchor_cheaper_than_displaced": sum(
                r["six_probes"] < r["six_displaced"] for r in group
            ),
            "median_anchor_over_displaced": median(
                r["six_probes"] / r["six_displaced"] for r in group
            ),
            "matches_speed_and_admissions": sum(r["matches_both"] for r in group),
            "overhead_in_mean_incumbents": {
                str(k): stats(group, k) for k in (0, 1, 10)
            },
        }
    return {
        "scope": "post hoc duration prices on fixed portfolios",
        "tick": "one thousandth of a database time unit",
        "paired_scenarios": len(scenarios),
        "charged_readings_including_prefixes": 2 * sum(r["cap"] for r in scenarios),
        "worker_hours": None,
        "model_token_saving": None,
        "groups": details,
    }, scenarios


def write(folder):
    data, rows = calculate()
    folder.mkdir(exist_ok=True, parents=True)
    (folder / "duration.json").write_text(
        json.dumps(data, indent=2, sort_keys=True) + "\n"
    )
    with (folder / "duration.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    for name, item in write(p.parse_args().out)["groups"].items():
        print(
            name,
            item["anchor_cheaper_than_displaced"],
            round(item["median_anchor_over_displaced"], 3),
            item["overhead_in_mean_incumbents"]["0"],
        )
