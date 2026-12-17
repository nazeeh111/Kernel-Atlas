"""Match committed predictions to disjoint scoring repetitions and bill lookups."""

from __future__ import annotations

import math
import statistics as st

from atlas.metrics import paired_bootstrap
from atlas.replay import price

from .forecast import CONDITIONS, ESTIMATORS, PROBES, bank, gain, prefix
from .panels import BANK, CUT, FAMILIES, PANELS, PER, SCORE, SOURCES, START


def tails(row):
    return st.median(row["times_ms"][CUT:]) if row["status"] == "ok" else None


def separate(table, panel):
    """Expose only bank and calibration summaries. No costs or test measurements."""
    base = panel * PER
    values = [prefix(row) for row in table["rows"][base : base + START]]
    selected = bank(values[:BANK])
    return dict(
        ref=selected,
        labels=[gain(values[selected], t) if selected is not None else None for t in values[BANK:]],
    )


def reader(available, heldout):
    def buy(f, j):
        if f == heldout or f not in FAMILIES or type(j) is not int or not BANK <= j < START:
            raise ValueError("prohibited lookup")
        return available[f]["labels"][j - BANK]

    return buy


def lookup_cost(target, panel, heldout, method, events):
    keys = [(e["family"], e["index"]) for e in events]
    expected = PROBES if method in ("greedy", "fixed") else 0
    if len(keys) != expected or len(set(keys)) != expected:
        raise ValueError("unexpected calibration count")
    if any(
        f == heldout or f not in FAMILIES or type(j) is not int or not BANK <= j < START
        for f, j in keys
    ):
        raise ValueError("unauthorized calibration")
    banks = [(f, j) for f in sorted({f for f, _ in keys}) for j in range(BANK)]

    def charges(schedule):
        return [price(target[f]["rows"][panel * PER + j]) for f, j in schedule]

    calibration = charges(keys)
    setup = charges(banks)
    return dict(
        probes=len(events),
        probe_failures=sum(e["label"] is None for e in events),
        bank_rows=len(banks),
        imputations=sum(x["imputed"] for x in calibration + setup),
        probe_s=math.fsum(x["trace_s"] for x in calibration),
        bank_s=math.fsum(x["trace_s"] for x in setup),
    )


def ranks(values):
    order = sorted(range(len(values)), key=values.__getitem__)
    result = [0.0] * len(order)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and values[order[i]] == values[order[j]]:
            j += 1
        for k in range(i, j):
            result[order[k]] = (i + j - 1) / 2
        i = j
    return result


def loss(rows, key):
    valid = [r for r in rows if r["observed"] is not None]
    x = [r[key] for r in valid]
    y = [r["observed"] for r in valid]
    rho = st.correlation(ranks(x), ranks(y)) if len(set(x)) > 1 and len(set(y)) > 1 else None
    top = max(rows, key=lambda r: r[key])
    offer = top[key] >= math.log(1.03)
    z = top["observed"]
    return dict(
        eligible=len(valid),
        invalid=len(rows) - len(valid),
        mae=st.fmean(abs(a - b) for a, b in zip(x, y)) if valid else None,
        failure_mae=st.fmean(
            abs(r[key] - (r["observed"] if r["observed"] is not None else -2.0)) for r in rows
        ),
        spearman=rho,
        lead=top["index"],
        proposed=offer,
        invalid_lead=offer and z is None,
        harmful=offer and z is not None and z < -math.log(1.03),
        missed=not offer and any(v >= math.log(1.03) for v in y),
        lead_log_gain=z,
    )


def score(target, pending):
    f = pending["family"]
    i = pending["panel"]
    refs = separate(target[f], i)
    base = i * PER
    x = target[f]["rows"][base : base + PER]
    ref = refs["ref"]
    reference = tails(x[ref]) if ref is not None else None
    preds = pending["predictions"]
    if [p["index"] for p in preds] != list(range(START, PER)) or len(preds) != SCORE:
        raise ValueError("inconsistent test set")
    labels = [dict(**p, observed=gain(reference, tails(x[p["index"]]))) for p in preds]
    results = []
    for method in ESTIMATORS:
        events = pending["probes"].get(method, [])
        costs = lookup_cost(target, i, f, method, events)
        results.append(
            dict(
                family=f,
                condition=pending["condition"],
                panel=i,
                method=method,
                reference=ref,
                reference_valid=reference is not None,
                **costs,
                **loss(labels, method),
            )
        )
    return labels, results


def mean(rows, key):
    xs = [r[key] for r in rows if r[key] is not None]
    return st.fmean(xs) if len(xs) == len(rows) else None


def aggregate(records):
    rows = []
    for condition in CONDITIONS:
        for family in (*FAMILIES, "all"):
            for method in ESTIMATORS:
                block = [
                    r
                    for r in records
                    if r["condition"] == condition
                    and r["method"] == method
                    and (r["family"] == family or family == "all")
                ]
                expected = {
                    (f, i)
                    for i in range(PANELS)
                    for f in FAMILIES
                    if f == family or family == "all"
                }
                if (
                    len(block) != len(expected)
                    or {(r["family"], r["panel"]) for r in block} != expected
                ):
                    raise ValueError("missing or duplicate panel")
                counts = {
                    key: sum(r[key] for r in block)
                    for key in (
                        "eligible",
                        "invalid",
                        "proposed",
                        "harmful",
                        "invalid_lead",
                        "missed",
                        "probes",
                        "bank_rows",
                        "probe_failures",
                        "imputations",
                    )
                }
                rows.append(
                    dict(
                        condition=condition,
                        family=family,
                        method=method,
                        folds=len(block),
                        **counts,
                        mae=mean(block, "mae"),
                        failure_mae=mean(block, "failure_mae"),
                        spearman=mean(block, "spearman"),
                        empty_banks=sum(not r["reference_valid"] for r in block),
                        mean_probe_s=mean(block, "probe_s"),
                        mean_bank_s=mean(block, "bank_s"),
                    )
                )
    return rows


def comparisons(records):
    deltas = []
    for condition in CONDITIONS:
        for control in ("source", "specs", "fixed", *SOURCES):
            values = {}
            for mode in ("greedy", control):
                subset = [r for r in records if r["condition"] == condition and r["method"] == mode]
                values[mode] = [
                    mean([r for r in subset if r["panel"] == i], "mae") for i in range(PANELS)
                ]
            diffs = [
                a - b if a is not None and b is not None else None
                for a, b in zip(values["greedy"], values[control], strict=True)
            ]
            ok = None not in diffs
            ci = paired_bootstrap(diffs, seed=55817, draws=5000) if ok else None
            deltas.append(
                dict(
                    condition=condition,
                    control=control,
                    paired_deltas=diffs,
                    estimate=st.fmean(diffs) if ok else None,
                    interval=ci,
                    improves=bool(ci and ci[1] < 0),
                )
            )
    primary = [
        x for x in deltas if x["condition"] == "familiar" and x["control"] in ("source", "specs")
    ]
    if len(records) != len(CONDITIONS) * len(FAMILIES) * PANELS * len(ESTIMATORS):
        raise ValueError("incomplete study")
    aggregate(records)
    for r in records:
        if r["probes"] != (PROBES if r["method"] in ("fixed", "greedy") else 0):
            raise ValueError("mismatched probe counts")
    return dict(
        criterion_met=len(primary) == 2 and all(r["improves"] for r in primary), comparisons=deltas
    )
