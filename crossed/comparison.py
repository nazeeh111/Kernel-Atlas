"""Rank complete operating points, never a synthetic envelope of their coordinates."""

from __future__ import annotations

import math
import random
import statistics as st
from collections import Counter, defaultdict
from fractions import Fraction

from atlas.metrics import dominates, quantile
from stability import inputs as previous

from . import frame as f
from .criteria import HORIZONS, average, compare, effects, winner, worker


def price_name(n):
    return "available" if n is None else str(n)


def draw_view(points, p, s, cap=16):
    return {m: points[p, s, m, cap] for m in f.MODES}


def validate_grid(points):
    if set(points) != {(*cell, c) for cell in f.cells() for c in f.CAPS}:
        raise ValueError("incomplete grid")
    for key, p in points.items():
        if (
            key != (p["profile"], p["seed"], p["policy"], p["checkpoint"])
            or p["accepted"] / 24 != p["coverage"]
        ):
            raise ValueError("misidentified point")
        if p["policy"] in f.AGENTS and (p["tokens"] <= 0 or p["source_seconds"] != 0):
            raise ValueError("missing agent meter")


def minimum(a, b):
    """Least positive n satisfying 2(Ga + Sa/n) <= Gb + Sb/n."""

    def exact(x):
        if type(x) not in (int, float) or not math.isfinite(x) or x < 0:
            raise ValueError("invalid price")
        return Fraction(str(x))

    surplus = exact(b["gpu_seconds"]) - 2 * exact(a["gpu_seconds"])
    needed = 2 * exact(a["source_seconds"]) - exact(b["source_seconds"])
    if needed <= surplus:
        return 1
    return math.ceil(needed / surplus) if surplus > 0 else None


def signature(group):
    """Test decisions independently after repricing, even near a float tie."""
    a = group[f.CANDIDATE]
    return (
        winner(group),
        winner(group, f.EXTENDED),
        tuple(
            (m, minimum(a, b), [compare(a, b, n) for n in HORIZONS])
            for m, b in sorted(group.items())
        ),
    )


def same_decisions(recorded, raw):
    for p, s in f.DRAWS:
        for c in f.CAPS:
            if signature(draw_view(recorded, p, s, c)) != signature(draw_view(raw, p, s, c)):
                raise ValueError("changed draw decision after independent repricing")
        for n in HORIZONS:

            def members(data):
                points = [data[p, s, m, c] for m in f.MODES for c in f.CAPS]
                priced = [dict(x, gpu_seconds=worker(x, n)) for x in points]
                return [not any(dominates(other, row) for other in priced) for row in priced]

            if members(recorded) != members(raw):
                raise ValueError("changed frontier after independent repricing")
    for equal in (False, True):

        def aggregate(table):
            return {
                m: average([table[p, s, m, 16] for p, s in f.DRAWS], equal_profiles=equal)
                for m in f.MODES
            }

        if signature(aggregate(recorded)) != signature(aggregate(raw)):
            raise ValueError("changed pooled decision after independent repricing")
    for rows in (recorded, raw):
        bridge(rows)
    p, s = f.DRAWS[0]
    for n in HORIZONS:

        def primary(table):
            return compare(table[p, s, "atlas", 8], table[p, s, "evolution", 16], n)

        if primary(recorded) != primary(raw):
            raise ValueError("changed historical comparison")


def paired(a, b, n):
    if a["checkpoint"] != b["checkpoint"] or (a["profile"], a["seed"]) != (b["profile"], b["seed"]):
        raise ValueError("unpaired operating points")
    return dict(
        profile=a["profile"],
        seed=a["seed"],
        policy=a["policy"],
        cap=a["checkpoint"],
        reference=b["policy"],
        archive=price_name(n),
        candidate_s=worker(a, n),
        reference_s=worker(b, n),
        candidate_speed=a["speed"],
        reference_speed=b["speed"],
        candidate_admissions=a["accepted"],
        reference_admissions=b["accepted"],
        candidate_tokens=a["tokens"],
        reference_tokens=b["tokens"],
        **effects(a, b, n),
        **compare(a, b, n),
    )


def matrix(points):
    validate_grid(points)
    priced = []
    pairs = []
    for p, s in f.DRAWS:
        pool = [points[p, s, m, c] for m in f.MODES for c in f.CAPS]
        for n in HORIZONS:
            costs = [dict(x, gpu_seconds=worker(x, n)) for x in pool]
            for x, b in zip(pool, costs, strict=True):
                priced.append(
                    dict(
                        x,
                        archive=price_name(n),
                        worker_s=b["gpu_seconds"],
                        worker_hours=b["gpu_seconds"] / 3600,
                        first_result_s=b["marginal_first_seconds"]
                        + (b["source_seconds"] / n if n else 0),
                        frontier=not any(dominates(a, b) for a in costs),
                    )
                )
            for cap in f.CAPS:
                group = draw_view(points, p, s, cap)
                a = group[f.CANDIDATE]
                lead = winner(group)
                extended = winner(group, f.EXTENDED)
                for name, b in group.items():
                    if name == f.CANDIDATE:
                        continue
                    row = paired(a, b, n)
                    row.update(
                        fastest_agent=name == lead,
                        fastest_extended=name == extended,
                        metered_agent=name in f.AGENTS,
                        min_uses_half_worker=minimum(a, b),
                    )
                    pairs.append(row)
    return priced, pairs


def bridge(points):
    # Hold all other axes unchanged at each step, including tie order.
    mixed = {(r["profile"], r["seed"]): r for r in previous.scenarios()}
    rows = []
    order = ("original", "complete_agents", "fixed_policy", "fixed_cap")
    for p, s in f.DRAWS:
        old = mixed[p, s]
        for step in order:
            mode = old["choice"] if step in order[:2] else f.CANDIDATE
            cap = old["cap"] if step != "fixed_cap" else 16
            controls = tuple(old["agents"]) if step == "original" else f.AGENTS
            group = draw_view(points, p, s, cap)
            best = winner(group, controls)
            row = paired(group[mode], group[best], None)
            row.update(step=step, agents=len(controls))
            if step == "original" and (row["joint"] != old["was_passed"] or best != old["fixed"]):
                raise ValueError("different matched parent comparison")
            rows.append(row)
    if sum(r["joint"] for r in rows if r["step"] == "original") != 3:
        raise ValueError("lost the original matched series")
    return rows


def breakdown(rows):
    result = {
        k: sum(r[k] for r in rows)
        for k in ("speed", "admissions", "half_time", "half_tokens", "joint")
    }
    result.update(
        total=len(rows),
        quality=sum(r["speed"] and r["admissions"] for r in rows),
        ties=sum(r["candidate_speed"] == r["reference_speed"] for r in rows),
        references=dict(Counter(r["reference"] for r in rows)),
    )
    for k in ("speed", "admissions", "half_time", "half_tokens"):
        result[k + "_only_miss"] = sum(
            not r[k]
            and all(
                r[name] for name in ("speed", "admissions", "half_time", "half_tokens") if name != k
            )
            for r in rows
        )
    return result


def costs(group):
    if not group:
        raise ValueError("empty price group")
    times = [p["marginal_first_seconds"] for p in group]
    tokens = [p["first_tokens"] for p in group]
    suffixes = {price_name(n): st.fmean(worker(p, n) for p in group) for n in HORIZONS}
    return dict(
        n=len(group),
        first_s=st.fmean(times),
        first_tokens=st.fmean(tokens),
        cold_first_s=st.fmean(p["cold_first_seconds"] for p in group),
        amortized_s_per_task=suffixes["available"] / 24,
        per_task_tokens=st.fmean(p["tokens"] for p in group) / 24,
        suite_seconds=suffixes,
        trials=sum(p["attempts"] for p in group),
        failed=sum(p["failed"] for p in group),
        gates=sum(p["offers"] for p in group),
        admitted=sum(p["accepted"] for p in group),
    )


def scoreboard(points, pairs, mixed, complete_meter):
    final = [r for r in pairs if r["cap"] == 16]
    reps = [r for r in final if r["metered_agent"]]
    if len(reps) != 92 * len(HORIZONS):
        raise ValueError("incomplete agent comparisons")
    summary = {}
    for n in HORIZONS:
        label = price_name(n)
        rows = [r for r in reps if r["archive"] == label]
        passed = Counter((r["profile"], r["seed"]) for r in rows if r["joint"])
        total = sum(v == len(f.AGENTS) for v in passed.values())
        summary[label] = dict(
            tests=breakdown(rows),
            all_agents=total,
            uniform_arithmetic=total == len(f.DRAWS),
            uniform_claim=total == len(f.DRAWS) and complete_meter,
            by_agent={m: breakdown([r for r in rows if r["reference"] == m]) for m in f.AGENTS},
            fastest=breakdown([r for r in rows if r["fastest_agent"]]),
            expanded=breakdown(
                [r for r in final if r["archive"] == label and r["fastest_extended"]]
            ),
        )
    p, s = f.DRAWS[0]
    a, b = points[p, s, "atlas", 8], points[p, s, "evolution", 16]
    primary = dict(
        policy="atlas",
        checkpoint=8,
        reference="evolution",
        reference_cap=16,
        warm=compare(a, b),
        cold=compare(a, b, 1),
    )
    if not primary["warm"]["joint"] or primary["cold"]["joint"]:
        raise ValueError("registered H100 result changed")
    summary["primary_h100"] = primary
    summary["bridge"] = {
        k: breakdown([r for r in mixed if r["step"] == k])
        for k in dict.fromkeys(r["step"] for r in mixed)
    }
    summary["by_policy"] = {m: costs([points[p, s, m, 16] for p, s in f.DRAWS]) for m in f.MODES}
    for label, subset in {
        **{p: (p,) for p in f.PROFILES},
        "earlier": f.PROFILES[:2],
        "originally_held_out": f.PROFILES[2:],
    }.items():
        rows = [r for r in reps if r["archive"] == "available" and r["profile"] in subset]
        summary.setdefault("profiles", {})[label] = dict(
            fastest=breakdown([r for r in rows if r["fastest_agent"]]),
            all_agents=sum(
                all(q["joint"] for q in rows if q["seed"] == s and q["profile"] == p)
                for p, s in f.DRAWS
                if p in subset
            ),
        )
    return summary


def samples(n=f.REPS):
    gen = random.Random(f.SEED)
    groups = [[k for k, (p, s) in enumerate(f.DRAWS) if p == name] for name in f.PROFILES]
    for _ in range(n):
        yield [k for g in groups for k in gen.choices(g, k=len(g))]


def intervals(values):
    return {k: [quantile(x, q) for q in (0.025, 0.975)] for k, x in values.items()}


def uncertainty(points, *, repetitions=f.REPS):
    """Hold a named agent fixed, then rerank all four on the very same resamples."""
    if type(repetitions) is not int or repetitions < 1:
        raise ValueError("no resamples")
    groups = [draw_view(points, *d) for d in f.DRAWS]
    inputs = {m: [g[m] for g in groups] for m in f.MODES}
    inputs["per_draw"] = [g[winner(g)] for g in groups]
    out = {}
    for key, equal in (("draw", False), ("profile", True)):
        estimates = {m: average(rows, equal_profiles=equal) for m, rows in inputs.items()}
        best = winner(estimates)
        a = estimates[f.CANDIDATE]
        ratios = {m: effects(a, r) for m, r in estimates.items() if m != f.CANDIDATE}
        aggregate = {m: compare(a, r) for m, r in estimates.items() if m != f.CANDIDATE}
        cold = {m: compare(a, r, 1) for m, r in estimates.items() if m != f.CANDIDATE}
        counts = Counter()
        res = defaultdict(lambda: defaultdict(list))
        scores = {}
        for m in (f.CANDIDATE, *f.AGENTS, "per_draw"):
            scores[m] = [
                tuple((math.log(r["speed"]), r["accepted"], r["gpu_seconds"], r["tokens"]))
                for r in inputs[m]
            ]
        # Divide by each profile count first in the equal-profile analysis.
        groupsizes = Counter(p for p, _ in f.DRAWS)
        weights = [
            1 / (len(f.PROFILES) * groupsizes[p]) if equal else 1 / len(f.DRAWS) for p, s in f.DRAWS
        ]
        for indexes in samples(repetitions):
            pooled = {}
            for m, rows in scores.items():
                log, accepted, workers, tokens = [
                    math.fsum(weights[i] * rows[i][j] for i in indexes) for j in range(4)
                ]
                pooled[m] = dict(
                    speed=math.exp(log),
                    accepted=accepted,
                    gpu_seconds=workers,
                    tokens=tokens,
                    source_seconds=estimates[m]["source_seconds"],
                )
            selected = winner(pooled)
            counts[selected] += 1
            for m in (*f.AGENTS, "per_draw", "reselected"):
                effect = effects(pooled[f.CANDIDATE], pooled[selected if m == "reselected" else m])
                for k, x in effect.items():
                    res[m][k].append(x)
        out[key] = dict(
            repetitions=repetitions,
            winner=best,
            expanded_winner=winner(estimates, f.EXTENDED),
            fixed_intervals=intervals(res[best]),
            reselected_intervals=intervals(res.pop("reselected")),
            reselected_counts=dict(counts),
            conditional={m: intervals(v) for m, v in res.items()},
            estimates=estimates,
            ratios=ratios,
            warm=aggregate,
            cold=cold,
        )
    return out
