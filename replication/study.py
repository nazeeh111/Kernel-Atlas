"""Sequential archive study. Lock, calibrate on a few rows, commit predictions, then score."""

from __future__ import annotations

import argparse
import itertools
import math
from pathlib import Path

from atlas.archive import load_panel, store_panel
from atlas.checks import equivalent
from atlas.core import ROOT, digest, read, save
from scripts.report import table

from .forecast import (
    CONDITIONS,
    ESTIMATORS,
    PROBES,
    bank,
    design,
    device,
    forecast,
    gain,
    ids,
    layout,
    prefix,
)
from .panels import (
    BANK,
    BASE,
    CUT,
    FAMILIES,
    PANELS,
    PER,
    SOURCES,
    START,
    TARGET,
    audit,
    catalog,
    checked,
    columns,
    extract,
    name,
    obtain,
)
from .scoring import aggregate, comparisons, reader, score, separate
from .seal import verify

FOLDS = tuple(itertools.product(FAMILIES, CONDITIONS))


def purchase_plan(plan):
    requested = {f: set() for f in FAMILIES}
    for f, c in FOLDS:
        _, _, sets = layout(plan, f, c)
        for pool in sets.values():
            for other, j in ids(pool):
                if other == f or not BANK <= j < START:
                    raise ValueError("invalid calibration query")
                requested[other].add(j)
    return requested


def purchases(plan, read_prefix):
    """Issue requests without access to any scoring label."""
    requests = purchase_plan(plan)
    data = {}
    for f, indices in requests.items():
        labels = [None] * (START - BANK)
        b = None
        if indices:
            bank_times = [read_prefix(f, j) for j in range(BANK)]
            b = bank(bank_times)
            for j in sorted(indices):
                y = read_prefix(f, j)
                labels[j - BANK] = gain(bank_times[b], y) if b is not None else None
        data[f] = dict(ordered=sorted(indices), ref=b, labels=labels)
    return data


def calibrate(raw, fetch, out):
    root = verify()["root"]
    sources = catalog()
    records = {}
    for f in FAMILIES:
        ref = sources[SOURCES[0], f]
        _, records[f] = columns(obtain(raw, TARGET, f, fetch), ref)

    def read_prefix(f, j):
        if not 0 <= j < START:
            raise ValueError("score data inaccessible")
        key = sources[SOURCES[0], f]["keys"][i * PER + j]
        record = records[f].get(key)
        # Only the reported success type and first five timings feed the policy.
        if record is None:
            return None
        return prefix(dict(time_ms=record.get("time"), times_ms=(record.get("times") or [])[:CUT]))

    for i in range(PANELS):
        plan = design(sources, i)
        bought = purchases(plan, read_prefix)
        store_once(out / f"prefix-{i:02d}.json.gz", dict(panel=i, root=root, bought=bought))
        print("calibration", i, flush=True)


def make_forecasts(plan, bought):
    predictions = []
    for f, c in FOLDS:
        limited = {k: v for k, v in bought.items() if k != f}

        def callback(other, j):
            if other not in limited or j not in limited[other]["ordered"]:
                raise ValueError("no purchase")
            return reader(limited, f)(other, j)

        predictions.append(forecast(plan, f, c, callback))
    return predictions


def store_once(path, record):
    if path.exists():
        equivalent(load_panel(path), record)
    else:
        store_panel(path, record)


def predict(directory, *, full=False):
    root = verify()["root"]
    sources = catalog()
    ids = []
    for i in range(PANELS):
        charge = load_panel(directory / f"prefix-{i:02d}.json.gz")
        if charge["panel"] != i or charge["root"] != root:
            raise ValueError("wrong calibration provenance")
        dest = directory / f"panel-{i:02d}.json.gz"
        if full or not dest.exists():
            predictions = make_forecasts(design(sources, i), charge["bought"])
            store_once(dest, dict(root=root, panel=i, charge=digest(charge), forecasts=predictions))
        record = load_panel(dest)
        check_record(record, charge, root, i)
        ids.append(digest(record))
        print("predicted", i, flush=True)
    payload = dict(root=root, panels=ids, manifest=digest(ids))
    file = directory / "sealed.json"
    if file.exists():
        equivalent(read(file), payload)
    else:
        save(file, payload)
    print("prediction digest", payload["manifest"])


def check_record(record, charge, root, i):
    if record["root"] != root or record["panel"] != i or record["charge"] != digest(charge):
        raise ValueError("wrong prediction provenance")
    if [(v["family"], v["condition"]) for v in record["forecasts"]] != list(FOLDS):
        raise ValueError("missing forecast")
    for fold in record["forecasts"]:
        f = fold["family"]
        if fold["panel"] != i or set(fold["probes"]) != {"greedy", "fixed"}:
            raise ValueError("wrong fold or calibration policy")
        for events in fold["probes"].values():
            if len(events) != PROBES or len({(r["family"], r["index"]) for r in events}) != PROBES:
                raise ValueError("missing or duplicate probe")
            for r in events:
                name, j = r["family"], r["index"]
                if (
                    name == f
                    or name not in FAMILIES
                    or type(j) is not int
                    or not BANK <= j < START
                    or j not in charge["bought"][name]["ordered"]
                ):
                    raise ValueError("unexpected calibration label")
                equivalent(charge["bought"][name]["labels"][j - BANK], r["label"])


def verify_manifest(directory):
    if not (directory / "sealed.json").is_file():
        raise ValueError("commit predictions before opening scores")
    root = verify()["root"]
    hashes = []
    for i in range(PANELS):
        record = load_panel(directory / f"panel-{i:02d}.json.gz")
        charge = load_panel(directory / f"prefix-{i:02d}.json.gz")
        check_record(record, charge, root, i)
        for fold in record["forecasts"]:
            rows = fold["predictions"]
            if [r["index"] for r in rows] != list(range(START, PER)) or any(
                set(r) != {"index", *ESTIMATORS} for r in rows
            ):
                raise ValueError("forecast positions or estimators changed")
        hashes.append(digest(record))
    equivalent(
        read(directory / "sealed.json"), dict(root=root, panels=hashes, manifest=digest(hashes))
    )


def verify_fold(sources, target, i, charge, record):
    plan = design(sources, i)

    def buy(f, j):
        if not 0 <= j < START:
            raise ValueError("no access to evaluation rows")
        return prefix(target[f]["rows"][i * PER + j])

    bought = purchases(plan, buy)
    equivalent(charge["bought"], bought)
    equivalent(make_forecasts(plan, bought), record["forecasts"])


def separation(labels):
    d = device(TARGET)
    weights = {k: math.exp(-1.5 * d.distance(device(k))) for k in SOURCES}
    den = sum(weights.values())
    results = {}
    for c in CONDITIONS:
        forecasts = [r for block in labels if block["condition"] == c for r in block["scores"]]
        gaps = [abs(x["source"] - x["specs"]) for x in forecasts]
        results[c] = dict(
            mean_absolute=math.fsum(gaps) / len(gaps),
            max_absolute=max(gaps),
            mean_absolute_individual=math.fsum(
                abs(x[SOURCES[0]] - x[SOURCES[1]]) for x in forecasts
            )
            / len(forecasts),
        )
    return dict(weights={k: v / den for k, v in weights.items()}, gaps=results)


def report(directory, target_dir, out, *, raw, fetch=False):
    if raw is None:
        raise ValueError("original blobs required to verify scoring labels")
    verify_manifest(directory)
    extract(raw, BASE / "sources", fetch=fetch, compare=True)
    extract(raw, target_dir, fetch=fetch, compare=True, target=True, forecasts=directory)
    root = verify()["root"]
    sources = catalog()
    seal = read(directory / "sealed.json")
    target = {
        f: checked(load_panel(name(target_dir, TARGET, f)), TARGET, f, sources[SOURCES[0], f])
        for f in FAMILIES
    }
    ids = []
    folds = []
    labels = []
    usable_prefix_only = {"bank_entries": 0, "selected_bank_winners": 0, "purchased_keys": 0}
    for i in range(PANELS):
        record = load_panel(directory / f"panel-{i:02d}.json.gz")
        charge = load_panel(directory / f"prefix-{i:02d}.json.gz")
        if charge["root"] != root or charge["panel"] != i:
            raise ValueError("wrong request")
        check_record(record, charge, root, i)
        ids.append(digest(record))
        for f, purchase in charge["bought"].items():
            if not purchase["ordered"]:
                continue
            observed = separate(target[f], i)
            equivalent(purchase["ref"], observed["ref"])
            for j in purchase["ordered"]:
                equivalent(purchase["labels"][j - BANK], observed["labels"][j - BANK])
            for j in [*range(BANK), *purchase["ordered"]]:
                entry = target[f]["rows"][i * PER + j]
                if entry["status"] != "ok" and prefix(entry) is not None:
                    usable_prefix_only["bank_entries" if j < BANK else "purchased_keys"] += 1
                    if j == purchase["ref"]:
                        usable_prefix_only["selected_bank_winners"] += 1
        verify_fold(sources, target, i, charge, record)
        for pending in record["forecasts"]:
            data, summaries = score(target, pending)
            labels.append(
                dict(panel=i, condition=pending["condition"], family=pending["family"], scores=data)
            )
            folds.extend(summaries)
        print("scored", i, flush=True)
    equivalent(seal, dict(root=root, panels=ids, manifest=digest(ids)))
    summary = aggregate(folds)
    receipts = [audit(sources[d, f]) for d in SOURCES for f in FAMILIES] + [
        audit(target[f]) for f in FAMILIES
    ]
    charge = dict(
        all_source_rows_s=math.fsum(r["lookup_s"] for r in receipts if r["device"] != TARGET),
        all_target_rows_s=math.fsum(r["lookup_s"] for r in receipts if r["device"] == TARGET),
        logical_probes_s=math.fsum(r["probe_s"] for r in folds),
        logical_banks_s=math.fsum(r["bank_s"] for r in folds),
        lookups=sum(r["probes"] for r in folds),
        failed_lookups=sum(r["probe_failures"] for r in folds),
        tokens=0,
        unit="component-time proxy, seconds",
    )
    result = dict(
        scope="archived timing forecast",
        seal=seal,
        admissions=False,
        bill=charge,
        prefix_without_complete_record=usable_prefix_only,
        descriptor_separation=separation(labels),
        checks=dict(reimported=9, replayed_folds=PANELS * len(FOLDS)),
        inputs=receipts,
        groups=summary,
        **comparisons(folds),
    )
    out.mkdir(exist_ok=True, parents=True)
    save(out / "report.json", result)
    table(out / "groups.csv", summary)
    table(out / "folds.csv", folds)
    store_panel(out / "scores.json.gz", labels)
    print("criterion", result["criterion_met"], charge)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("step", choices=("calibrate", "predict", "report"))
    p.add_argument("--raw", type=Path)
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--forecasts", type=Path, default=BASE / "forecasts")
    p.add_argument("--target", type=Path, default=BASE / "target")
    p.add_argument("--out", type=Path, default=ROOT / "scratch/prediction-audit")
    p.add_argument("--full", action="store_true")
    arg = p.parse_args()
    if arg.step == "calibrate":
        if not arg.raw:
            p.error("a local cache --raw is required")
        calibrate(arg.raw, arg.fetch, arg.forecasts)
    elif arg.step == "predict":
        predict(arg.forecasts, full=arg.full)
    else:
        report(arg.forecasts, arg.target, arg.out, raw=arg.raw, fetch=arg.fetch)
