"""Compare like checkpoints and stress the fixed transfer points against faster controls.

This is a retrospective comparator-selection sensitivity. No new timings,
policy training, or target decisions enter it. Costs remain paired with the
checkpoint that produced each comparator's speed and admission count.
"""

from __future__ import annotations

import argparse
import math
import statistics as st
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from atlas.core import save
from scripts.explorer import pack
from scripts.frontiers import AGENTS, label
from scripts.report import table
from scripts.reselect import compositions, percentile, score, vectors

TUNERS = {"gp", "scratch", "autotune", "kt_mls"}
POOLS = tuple(
    f"{family}_{end}"
    for family in ("agents", "expanded")
    for end in ("matched", "16", "any", "both4", "both8", "both16")
)


def uses(a, b):
    """Minimum positive deployment count for the worker condition alone.

    All external controls have zero source charge. Fail on a changed fee model.
    Use decimal-to-rational input to handle exact equality and tiny slack.
    """
    if b["setup"] or a["setup"] < 0 or min(a["worker"], b["worker"]) <= 0:
        raise ValueError("incompatible cost model")
    slack = Fraction(str(b["worker"])) - 2 * Fraction(str(a["worker"]))
    extra = 2 * Fraction(str(a["setup"]))
    if slack < 0 or (not slack and extra):
        return None
    return max(1, math.ceil(extra / slack)) if slack else 1


def rank(scores, eligible, points):
    # Identical order to the original speed-first ranking at cap 16.
    return max(eligible, key=lambda j: (*scores[j], -points[j]["worker"]))


def condition(a, b, x, y):
    return (
        x[0] >= y[0],
        x[1] >= y[1],
        2 * a["worker"] <= b["worker"],
        2 * a["tokens"] <= b["tokens"],
    )


def analyze(study):
    points = study["points"]
    idx = next(i for i, r in enumerate(points) if r["id"] == study["primary"])
    a = points[idx]
    scores = [(r["speed"], r["accepted"]) for r in points]
    by_cap = {r["cap"]: j for j, r in enumerate(points) if r["policy"] == a["policy"]}
    if set(by_cap) != {4, 8, 16} or by_cap[a["cap"]] != idx:
        raise ValueError("incomplete transfer checkpoints")
    compared = {}
    groups = {}
    for pool in POOLS:
        family, rule = pool.split("_")
        at = by_cap[int(rule[4:])] if rule.startswith("both") else idx
        compared[pool] = at
        cap = 16 if rule == "16" else points[at]["cap"]
        names = AGENTS if family == "agents" else AGENTS | TUNERS
        group = [
            j
            for j, r in enumerate(points)
            if r["policy"] in names and (rule == "any" or r["cap"] == cap)
        ]
        if not group or at in group:
            raise ValueError("no eligible comparator")
        groups[pool] = group
    obs = {p: rank(scores, group, points) for p, group in groups.items()}
    if points[obs["agents_16"]]["id"] != study["fastest"]:
        raise ValueError("changed fixed comparison")
    vectors_by_id = [vectors(r) for r in points]
    samples = {p: [] for p in POOLS}
    passed = Counter()
    for counts, n in compositions(6):
        alt = (
            scores if counts == (1,) * 6 else [score(v, counts) for v in vectors_by_id]
        )
        for p, candidates in groups.items():
            j = rank(alt, candidates, points)
            b = points[j]
            at = compared[p]
            samples[p].append((alt[at][0] / alt[j][0], n))
            if all(condition(points[at], b, alt[at], alt[j])):
                passed[p] += n
    out = []
    for name, j in obs.items():
        at = compared[name]
        a, b = points[at], points[j]
        if ("matched" in name or "both" in name) and a["cap"] != b["cap"]:
            raise ValueError("checkpoint mismatch")
        speed, coverage, worker, tokens = condition(a, b, scores[at], scores[j])
        ok = speed and coverage and worker and tokens
        k = uses(a, b)
        required = k if ok else None
        if required is not None and (
            2 * (a["worker"] + a["setup"] / required) > b["worker"] + 1e-10
            or (
                required > 1
                and 2 * (a["worker"] + a["setup"] / (required - 1))
                < b["worker"] - 1e-10
            )
        ):
            raise ValueError("nonminimal deployment threshold")
        out.append(
            {
                **label(study),
                "pool": name,
                "selected": a["id"],
                "reference": b["id"],
                "selected_cap": a["cap"],
                "reference_cap": b["cap"],
                "matched_cap": a["cap"] == b["cap"],
                "selected_speed": a["speed"],
                "reference_speed": b["speed"],
                "selected_count": a["accepted"],
                "reference_count": b["accepted"],
                "speed_ratio": a["speed"] / b["speed"],
                "admission_gap": a["accepted"] - b["accepted"],
                "first_worker_s": a["ready"],
                "first_cold_worker_s": a["ready"] + a["setup"],
                "reference_first_worker_s": b["ready"],
                "suite_worker_s": a["worker"],
                "source_build_s": a["setup"],
                "reference_worker_s": b["worker"],
                "model_tokens": a["tokens"],
                "reference_tokens": b["tokens"],
                "speed": speed,
                "coverage": coverage,
                "half_time": worker,
                "half_tokens": tokens,
                "joint": ok,
                "joint_positive_token_saving": ok and b["tokens"] > 0,
                "half_time_uses": k,
                "joint_uses": required,
                "resample_lower": percentile(samples[name], 0.025),
                "resample_upper": percentile(samples[name], 0.975),
                "resample_joint_fraction": passed[name] / 6**6,
            }
        )
    return out


def summary(rows):
    data = {}
    for p in POOLS:
        records = [r for r in rows if r["pool"] == p]
        if (
            len({(r["profile"], r["seed"]) for r in records}) != len(records)
            or len(records) != 23
        ):
            raise ValueError("expected 23 draws")
        minimum = [r["joint_uses"] for r in records if r["joint_uses"] is not None]
        data[p] = {
            "checkpoints": dict(Counter(str(r["reference_cap"]) for r in records)),
            "matched_cap": sum(r["matched_cap"] for r in records),
            "joint_at_matched_cap": sum(
                r["joint"] and r["matched_cap"] for r in records
            ),
            "positive_token_saving_passes": sum(
                r["joint_positive_token_saving"] for r in records
            ),
            "zero_price_tokens": sum(r["reference_tokens"] == 0 for r in records),
            "joint_zero_price_tokens": sum(
                r["joint"] and r["reference_tokens"] == 0 for r in records
            ),
            "met": {
                key: sum(r[key] for r in records)
                for key in ("speed", "coverage", "half_time", "half_tokens", "joint")
            },
            "by_reuses": {
                str(k): sum(x <= k for x in minimum) for k in (1, 10, 13, 100)
            },
            "uses_among_passes": sorted(minimum),
            "median_relative_speed": st.median(r["speed_ratio"] for r in records),
            "lower_at_least_one": sum(r["resample_lower"] >= 1 for r in records),
        }
    return {
        "scope": "retrospective speed-first comparator stress on already opened simulation draws",
        "resamples_per_draw": 6**6,
        "pools": data,
    }


def run(folder):
    data = pack()
    rows = [row for study in data["studies"] for row in analyze(study)]
    report = summary(rows)
    folder.mkdir(exist_ok=True, parents=True)
    table(folder / "checkpoints.csv", rows)
    save(folder / "checkpoints.json", report)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    for name, r in run(p.parse_args().out)["pools"].items():
        print(name, r["met"], r["positive_token_saving_passes"])
