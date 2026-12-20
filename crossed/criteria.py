"""Strict quality and budget decisions. A baseline is one whole observation."""

from __future__ import annotations

import math
import statistics as st

from atlas.metrics import numeric

from .frame import AGENTS, PROFILES

HORIZONS = (None, 1, 10, 100)
RESOURCES = ("accepted", "gpu_seconds", "tokens", "source_seconds")


def validate(p):
    if (
        not all(numeric(p[k]) and p[k] >= 0 for k in ("speed", *RESOURCES))
        or p["speed"] == 0
        or p["gpu_seconds"] == 0
        or p["accepted"] > 24
    ):
        raise ValueError("invalid decision coordinates")


def average(points, *, equal_profiles=False):
    if not points:
        raise ValueError("no observations")
    for point in points:
        validate(point)
    groups = [points]
    if equal_profiles:
        groups = [[p for p in points if p["profile"] == profile] for profile in PROFILES]
        if not all(groups) or sum(map(len, groups)) != len(points):
            raise ValueError("incomplete or unknown profile")

    def mean(f):
        return st.fmean(st.fmean(f(p) for p in group) for group in groups)

    return dict(
        speed=math.exp(mean(lambda p: math.log(p["speed"]))),
        **{k: mean(lambda p: p[k]) for k in RESOURCES},
    )


def winner(points, order=AGENTS):
    if not order or len(set(order)) != len(order):
        raise ValueError("unknown comparison pool")
    for key in order:
        validate(points[key])
    return max(
        order, key=lambda k: (points[k]["speed"], points[k]["accepted"], -points[k]["gpu_seconds"])
    )


def worker(row, horizon):
    if horizon is None:
        return row["gpu_seconds"]
    if type(horizon) is not int or horizon <= 0:
        raise ValueError("invalid deployment count")
    return row["gpu_seconds"] + row["source_seconds"] / horizon


def compare(a, b, horizon=None):
    validate(a)
    validate(b)
    checks = dict(
        speed=a["speed"] >= b["speed"],
        admissions=a["accepted"] >= b["accepted"],
        half_time=2 * worker(a, horizon) <= worker(b, horizon),
        half_tokens=2 * a["tokens"] <= b["tokens"],
    )
    return dict(**checks, joint=all(checks.values()))


def effects(a, b, horizon=None):
    return dict(
        speed_ratio=a["speed"] / b["speed"],
        coverage_gap=(a["accepted"] - b["accepted"]) / 24,
        worker_ratio=worker(a, horizon) / worker(b, horizon),
        token_ratio=a["tokens"] / b["tokens"] if b["tokens"] else None,
    )
