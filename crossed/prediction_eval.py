"""Score only closed task forecasts. Recreate prefix and reference charges on readback."""

from __future__ import annotations

import argparse
import math
import statistics as st
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from atlas.checks import equivalent
from atlas.core import OPS, ROOT, SCHEDULES, digest, read, save
from atlas.metrics import numeric, quantile
from atlas.policy import arms
from atlas.replay import losses
from challenge.runs import register
from followup.experiment import registered
from scripts import recount
from scripts.report import table
from stability.inputs import pack, unpack

from . import comparison, predict
from . import frame as f
from .collect import scenario

OUT = ROOT / "results/sibling-prediction"
KEYS = ("mae", "sign", "regret", "top_invalid")


def metrics(rows, truth, mode):
    if [r["code"] for r in rows] != list(SCHEDULES) or len(truth) != len(SCHEDULES):
        raise ValueError("changed schedules")
    if not all(numeric(row[mode]) for row in rows) or not all(
        z is None or numeric(z) for z in truth
    ):
        raise ValueError("nonfinite label")
    eligible = [i for i, z in enumerate(truth) if z is not None]
    if not eligible:
        raise ValueError("no valid estimate for a whole task")

    def best(indexes):
        return max(indexes, key=lambda i: rows[i][mode])

    result = dict(
        mae=st.fmean(abs(rows[i][mode] - truth[i]) for i in eligible),
        sign=st.fmean((rows[i][mode] > 0) == (truth[i] > 0) for i in eligible),
        regret=max(truth[i] for i in eligible) - truth[best(eligible)],
        top_invalid=truth[best(range(len(rows)))] is None,
        choice=rows[best(range(len(rows)))]["code"],
    )
    return result


def audit_task(sc, task, item):
    truth = [sc.prediction_target(task, a) for a in arms(task)]
    values = {m: metrics(item["forecasts"], truth, m) for m in predict.METHODS}
    for m in ("pilot", "online"):
        # Independently recompute with the original three-estimator reader.
        old = losses(
            [
                dict(x, probes=x[m], observed=z)
                for x, z in zip(item["forecasts"], truth, strict=True)
            ]
        )
        for test in ("source", "specs", m):
            a, b = old["probes" if test == m else test], values[test]
            for k in ("mae", "sign", "top_invalid"):
                equivalent(a[k], b[k])
            equivalent(a["conditional_log_regret"], b["regret"])
    return values, truth


def evaluate(closed):
    observations = []
    receipts = []
    fees = []
    tasks = {t.id: t for t in predict.TASKS}
    for (p, s), draw in zip(f.DRAWS, closed, strict=True):
        if (draw["profile"], draw["seed"]) != (p, s):
            raise ValueError("wrong draw")
        sc = scenario(p, s, f.CANDIDATE)
        history = defaultdict(list)
        issued = {r["task"]: r for r in draw["forecasts"]}
        if len(issued) != len(draw["forecasts"]) or len(issued) != 18:
            raise ValueError("duplicate or missing forecast")
        for t, buy in zip(tasks.values(), draw["purchases"], strict=True):
            if buy["task"] != t.id or buy["first"] != (len(history[t.op]) == 0):
                raise ValueError("different measurement order")
            if not buy["first"]:
                first = issued.pop(t.id)
                if first["earlier"] != history[t.op] or t.id in {x[0] for x in first["earlier"]}:
                    raise ValueError("forecast used its own task or wrong sibling")
                if (
                    first["op"] != t.op
                    or first["split"] != t.split
                    or first["category"] != t.category
                ):
                    raise ValueError("changed test group")
                values, truth = audit_task(sc, t, first)
                records = dict(
                    profile=p,
                    seed=s,
                    task=t.id,
                    op=t.op,
                    category=t.category,
                    split=t.split,
                    previous=len(history[t.op]),
                    valid=sum(x is not None for x in truth),
                )
                receipts.append(dict(records, log_gains=truth))
                observations.extend(dict(records, estimator=m, **v) for m, v in values.items())
            history[t.op].append([t.id, buy["code"], buy["log_ratio"]])
        if issued:
            raise ValueError("unscored forecast")
        pilots = [x for x in draw["purchases"] if x["first"]]
        if len(pilots) != 6:
            raise ValueError("incomplete pilot cohort")
        fees.append(
            dict(
                profile=p,
                seed=s,
                discovery_s=math.fsum(x["discovery_s"] for x in pilots),
                preparation_s=math.fsum(x["preparation_s"] for x in pilots),
                all_reference_s=math.fsum(x["preparation_s"] for x in draw["purchases"]),
                failed=sum(x["failed"] for x in pilots),
            )
        )
    if len(receipts) != 414 or len(observations) != 1656:
        raise ValueError("partial label grid")
    return observations, receipts, fees


def summarize(group, indices):
    seen = Counter((r["profile"], r["seed"], r["task"], r["estimator"]) for r in group)
    draws = defaultdict(list)
    for r in group:
        draws[r["profile"], r["seed"], r["estimator"]].append(r)
    sizes = {len(draws[p, s, m]) for p, s in f.DRAWS for m in predict.METHODS}
    if len(sizes) != 1 or sizes == {0} or max(seen.values()) != 1:
        raise ValueError("unbalanced forecast grouping")
    estimates = {}
    each = {}
    for m in predict.METHODS:
        cells = [r for r in group if r["estimator"] == m]
        estimates[m] = {k: st.fmean(r[k] for r in cells) for k in KEYS}
        estimates[m]["invalid_leads"] = sum(r["top_invalid"] for r in cells)
        each[m] = [st.fmean(x["mae"] for x in draws[p, s, m]) for p, s in f.DRAWS]
    results = {}
    for m in ("pilot", "online"):
        pairs = {}
        for other in ("source", "specs"):
            differences = [b - a for a, b in zip(each[other], each[m], strict=True)]
            delta = st.fmean(differences)
            recount.close(delta, estimates[m]["mae"] - estimates[other]["mae"], "unpaired block")
            values = [
                math.fsum(differences[j] for j in selected) / len(selected) for selected in indices
            ]
            pairs[other] = dict(
                delta=delta,
                improved_draws=sum(x < 0 for x in differences),
                interval=[quantile(values, q) for q in (0.025, 0.975)],
            )
        results[m] = dict(
            paired=pairs, improves_both=all(v["interval"][1] < 0 for v in pairs.values())
        )
    return dict(
        tasks=len(group) // 4,
        valid=sum(x["valid"] for x in group if x["estimator"] == "source"),
        estimates=estimates,
        contrasts=results,
    )


def build(folder, replay=True):
    root = f.check()
    closed = predict.read_all(root, replay=replay)
    with registered(), register():
        scores, labels, fees = evaluate(closed)
    indices = list(comparison.samples())
    panel = {"all": summarize(scores, indices)}
    for k, values in (("op", OPS), ("split", ("familiar", "novel")), ("previous", (1, 2, 3))):
        for v in values:
            panel[str(v)] = summarize([r for r in scores if r[k] == v], indices)
    fee = dict(
        pilot_attempts=len(fees) * 6,
        failed=sum(x["failed"] for x in fees),
        mean_pilot_s=st.fmean(x["discovery_s"] for x in fees),
        mean_with_references_s=st.fmean(x["preparation_s"] + x["discovery_s"] for x in fees),
        mean_all_reference_s=st.fmean(x["all_reference_s"] for x in fees),
        additional_search_charges=0,
    )
    result = dict(
        lock=root,
        prediction=digest(read(predict.DATA / "complete.json")),
        scope="retrospective first purchases in simulation, no deployment",
        gpu_action="keep",
        costs=fee,
        panels=panel,
        bootstrap=f.REPS,
    )
    folder.mkdir(exist_ok=False, parents=True)
    pack(folder / "truth.json.gz", labels)
    table(folder / "task-errors.csv", scores)
    table(folder / "payments.csv", fees)
    save(folder / "summary.json", result)
    return result


def verify():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        folder = Path(tmp) / "audit"
        result = build(folder)
        for p in folder.iterdir():
            if p.suffix == ".gz":
                if unpack(p) != unpack(OUT / p.name):
                    raise ValueError("changed labels")
            elif p.read_bytes() != (OUT / p.name).read_bytes():
                raise ValueError("changed " + p.name)
        return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    result = build(args.out) if args.out else verify()
    print(result["costs"])
    print(result["panels"]["all"])
