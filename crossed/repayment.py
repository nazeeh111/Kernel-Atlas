"""Propagate the frozen confirmation decisions to the cost of a repeated graph."""

from __future__ import annotations

import argparse
import bisect
import math
import statistics as st
import tempfile
from collections import defaultdict
from itertools import product
from pathlib import Path

from atlas.core import ROOT, Task, digest, file_hash, read, save
from atlas.metrics import numeric, payback
from challenge.runs import register
from followup.experiment import registered
from scripts.report import table
from stability import inputs, law
from stability.inputs import ASSOCIATIONS, REPS, TASKS

from . import evidence, invocations, reconfirm
from . import frame as f
from .comparison import price_name
from .criteria import HORIZONS

OUT = ROOT / "results/repayment"
CALLS = (10**6, 10**8, 10**9, 10**10)
MODES = (f.CANDIDATE, *f.AGENTS)
GRAPH = (
    Task("gemm", 512, 1024, 128),
    *(Task(m, 512, 1024) for m in ("axpby", "bias_relu", "silu_gate")),
)


def branches(stage_options):
    """Map each possible subset of accepted graph offers to the nominal gain and its mass."""
    support = {}
    for selected in product(*stage_options):
        key = sum(x[0] for x in selected)
        probability = math.prod(x[1] for x in selected)
        saving = sum(x[2] for x in selected) - sum(x[3] for x in selected)
        if key in support or not (0 <= probability <= 1) or not numeric(saving):
            raise ValueError("invalid graph distribution")
        support[key] = (saving, probability)
    if not math.isclose(math.fsum(mass for _, mass in support.values()), 1, rel_tol=1e-12):
        raise ValueError("missing graph probability")
    return support


def same_payment(graph_bill, timing_charge, before, after):
    # Raw search and independently regrouped confirmation sums can round
    # differently. Both must yield precisely the same integer threshold.
    fee = graph_bill["upfront_s"]
    return (
        abs(fee - timing_charge) <= 16 * math.ulp(timing_charge)
        and graph_bill == payback(fee, before, after)
        and graph_bill["calls"] == invocations.first(timing_charge, before - after)
        and graph_bill["calls"] == invocations.first(fee, before - after)
    )


def check_prices(applications, rows):
    # Every original charge must agree exactly with its issued checkpoint.
    remaining = set(applications)
    for row in rows:
        if row["archive"] != "available" or row["checkpoint"] != "16" or row["policy"] not in MODES:
            continue
        key = (row["profile"], int(row["seed"]), row["policy"])
        if key not in remaining:
            raise ValueError("duplicate or unknown primary bill")
        remaining.remove(key)
        graph = applications[key]
        target = float(row["gpu_seconds"])
        if (
            target != graph["target"]["upfront_s"]
            or target + float(row["source_seconds"]) != graph["cold"]["upfront_s"]
        ):
            raise ValueError("incorrect original price")
    if remaining:
        raise ValueError("missing primary bill")


def stage_law(sc, panel, method, graph):
    """Reconcile original application choices before using the counterfactual gate bits."""
    point = panel["scenario"]["points"][method]
    choices, expected = [], []
    offered_mask = 0
    for index, t in enumerate(GRAPH):
        vendor, compiled = (sc.time(t, k) for k in ("vendor", "compiled"))
        ref = min(vendor, compiled)
        code = point["offered"].get(t.id) if index else None
        selected, after, prob = "incumbent", ref, 0.0
        opts = []
        if code:
            flag = 1 << TASKS.index(t.id)
            offered_mask |= flag
            offer = panel["offers"][inputs.offer_key(t.id, code)]
            target = sc.time(t, code)
            values = [vendor, compiled, target]
            if (
                method not in offer["owners"]
                or values != offer["nominal_us"]
                or sc.invalid(t, code)
            ):
                raise ValueError("incorrect stage offer")
            prob = law.probability(values, sc.noise)
            if abs(prob - offer["probability"]) > 1e-12:
                raise ValueError("wrong admission law")
            opts.append((flag, prob, ref, target))
            if point["mask"] & flag:
                selected, after = code, target
        opts.append((0, 1 - prob, ref, ref))
        choices.append(opts)
        expected.append(dict(task=t.id, before_us=ref, after_us=after, selected=selected))
    before = sum(q["before_us"] for q in expected)
    after = sum(q["after_us"] for q in expected)
    if (
        expected != graph["steps"]
        or before != graph["before_us"]
        or after != graph["after_us"]
        or not same_payment(graph["target"], point["worker"], before, after)
        or not same_payment(graph["cold"], point["worker"] + point["source"], before, after)
    ):
        raise ValueError("different graph or application price")
    support = branches(choices)
    if (
        support[point["mask"] & offered_mask][0] != graph["target"]["saving_us_per_call"]
        or len(support) > 8
    ):
        raise ValueError("graph fails to reproduce its primary saving")
    return offered_mask, support


def distribution(calls, passes, probabilities):
    """Count infinity in every denominator. Higher quantiles can be infinite."""
    n = len(calls)
    if (
        not n
        or not probabilities
        or n % len(probabilities)
        or (passes is not None and len(passes) != n)
    ):
        raise ValueError("unaligned observations")
    finite = sorted(t for t in calls if t is not None)
    if any(type(t) is not int or t <= 0 for t in finite):
        raise ValueError("bad threshold")
    result = dict(
        draws=len(probabilities),
        observations=n,
        finite=len(finite),
        finite_probability=st.fmean(probabilities),
        finite_frequency=len(finite) / n,
        joint=sum(passes) if passes is not None else None,
    )
    for k, q in (("low", 1), ("median", 20), ("high", 39)):
        pos = (n * q + 39) // 40
        result[k] = finite[pos - 1] if pos <= len(finite) else None
    joint = (
        sorted(t for t, ok in zip(calls, passes, strict=True) if ok and t is not None)
        if passes is not None
        else None
    )
    for b in CALLS:
        result[f"repaid_{b}"] = bisect.bisect_right(finite, b)
        result[f"joint_paid_{b}"] = bisect.bisect_right(joint, b) if joint is not None else None
    return result


def paid(point, series, horizon):
    fees = series["worker"]
    extra = 0.0 if horizon is None else point["source"] / horizon
    if (
        len(fees) != REPS
        or len(series["mask"]) != REPS
        or len(series["speed"]) != REPS
        or not numeric(extra)
        or extra < 0
        or not all(numeric(t) and t > 0 for t in fees)
    ):
        raise ValueError("missing time or mask")
    return [w + extra for w in fees]


def thresholds(savings, charges):
    return [invocations.first(w, dt) for dt, w in zip(savings, charges, strict=True)]


def repeat_one(sc, panel, apps, fixed, checks):
    points = panel["scenario"]["points"]
    if set(points) != set(MODES) or fixed not in f.AGENTS:
        raise ValueError("unknown comparator panel")
    rates = {}
    for m in MODES:
        mask, support = stage_law(sc, panel, m, apps[m])
        probability = math.fsum(p for delta, p in support.values() if delta > 0)
        rates[m] = mask, support, probability
    for association in ASSOCIATIONS:
        series = panel["series"][association]
        ref = series[fixed]
        for m in MODES:
            mask, support, prob = rates[m]
            current = series[m]
            deltas = [support[mask & x][0] for x in current["mask"]]
            for h in HORIZONS:
                charge = paid(points[m], current, h)
                calls = thresholds(deltas, charge)
                passed = None
                if m == f.CANDIDATE:
                    other = paid(points[fixed], ref, h)
                    passed = [
                        current["speed"][i] >= ref["speed"][i]
                        and current["mask"][i].bit_count() >= ref["mask"][i].bit_count()
                        and 2 * charge[i] <= other[i]
                        and 2 * points[m]["tokens"] <= points[fixed]["tokens"]
                        for i in range(REPS)
                    ]
                    if h in (None, 1) and sum(passed) != checks[association, h]:
                        raise ValueError("joint verdict does not match repeated comparison")
                yield (association, m, price_name(h)), calls, passed, prob


def compute(facts):
    # The caller verifies the full panel identities and all gate masks first.
    fixed = facts["baseline"]
    if facts != read(reconfirm.RESULTS / "summary.json") or facts["repetitions"] != REPS:
        raise ValueError("wrong timing study")
    earlier = reconfirm.prior_paths()
    committed = read(reconfirm.PANELS / "starts.json")
    latest = {
        e["draw"]: e["receipt"]
        for e in committed["events"]
        if e["state"] in ("complete", "recovered")
    }
    tables = inputs.table(reconfirm.RESULTS / "repeats.csv")
    expected = {}
    for r in tables:
        if r["reference"] != "fixed":
            continue
        key = (r["profile"], int(r["seed"]))
        if r["fixed"] != fixed or (key, r["clocks"], None) in expected:
            raise ValueError("ambiguous control")
        for h, k in ((None, "joint"), (1, "cold")):
            expected[key, r["clocks"], h] = int(r[k])
    records = read(f.OUT / "application.json")
    applications = {(r["profile"], r["seed"], r["policy"]): r for r in records}
    if len(records) != len(applications) or len(records) != len(f.DRAWS) * len(MODES):
        raise ValueError("incomplete graph inventory")
    check_prices(applications, inputs.table(f.OUT / "points.csv"))
    merged = defaultdict(lambda: ([], [], []))
    stats = []
    with registered(), register():
        for j, (p, s) in enumerate(f.DRAWS):
            path = earlier.get((p, s), reconfirm.PANELS / f"draw-{j:02d}.json.gz")
            if (p, s) not in earlier and file_hash(path) != latest[j]:
                raise ValueError("different repeat data")
            saved = inputs.unpack(path)
            panel = saved["panel"]
            case = panel["scenario"]
            if saved["digest"] != digest(panel) or (case["profile"], case["seed"], case["cap"]) != (
                p,
                s,
                16,
            ):
                raise ValueError("unbound graph draw")
            graphs = {m: applications.pop((p, s, m)) for m in MODES}
            checks = {(a, h): expected.pop(((p, s), a, h)) for a in ASSOCIATIONS for h in (None, 1)}
            sc = evidence.scenario(p, s, f.CANDIDATE)
            for key, calls, passed, prob in repeat_one(sc, panel, graphs, fixed, checks):
                a, m, price = key
                stats.append(
                    dict(
                        profile=p,
                        seed=s,
                        clocks=a,
                        policy=m,
                        archive=price,
                        **distribution(calls, passed, [prob]),
                    )
                )
                full, flags, probabilities = merged[key]
                full.extend(calls)
                if passed is not None:
                    flags.extend(passed)
                probabilities.append(prob)
    if (
        applications
        or expected
        or len(stats) != len(f.DRAWS) * len(MODES) * len(ASSOCIATIONS) * len(HORIZONS)
    ):
        raise ValueError("incomplete repayment grid")
    views = {a: {m: {} for m in MODES} for a in ASSOCIATIONS}
    for (a, m, price), (calls, flags, probabilities) in merged.items():
        if len(probabilities) != len(f.DRAWS) or len(calls) != len(f.DRAWS) * REPS:
            raise ValueError("incomplete repayment vector")
        views[a][m][price] = distribution(calls, flags if m == f.CANDIDATE else None, probabilities)
    return dict(
        reconfirmation=facts["lock"],
        baseline=fixed,
        views=views,
        repetitions_per_draw=REPS,
        calls=list(CALLS),
        gpu_action="keep",
        scope="simulated final gate variation on a fixed serial graph, infinite thresholds retained",
    ), stats


def write(out, facts):
    if out.exists():
        raise FileExistsError("choose a fresh output directory")
    report, rows = compute(facts)
    out.mkdir(parents=True)
    table(out / "draws.csv", rows)
    save(out / "summary.json", report)
    return report


def verify(facts):
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        dest = Path(tmp) / "recomputed"
        result = write(dest, facts)
        for name in ("draws.csv", "summary.json"):
            if (dest / name).read_bytes() != (OUT / name).read_bytes():
                raise ValueError("incorrect graph payments")
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="fresh output directory")
    args = parser.parse_args()
    receipt = reconfirm.verify()
    report = write(args.out, receipt) if args.out else verify(receipt)
    for association in ASSOCIATIONS:
        print(association, report["views"][association][f.CANDIDATE]["available"])
