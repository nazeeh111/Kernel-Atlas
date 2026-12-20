"""Separate capped per-task discoveries from paid calibration on disjoint shapes."""

from __future__ import annotations

import argparse
import math
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from atlas.core import ROOT, read
from scripts.report import table
from stability.inputs import table as rows

from . import evidence, readback
from . import frame as f

REPORT = ROOT / "results/trial-counts.csv"


def count(run, split, cap, point):
    targets = {t["id"] for t in split["test"]}
    calibrators = {t["id"] for t in split["probes"]}
    if cap not in f.CAPS or len(targets) != 24 or targets & calibrators:
        raise ValueError("overlapping splits or unknown cap")
    probes = run["probes"]
    if any(r["task"] not in calibrators for r in probes):
        raise ValueError("calibration outside the calibration split")
    fee = readback.charge_probes(probes, run["device"], run["seed"])
    local = []
    bills = []
    for fam in run["families"]:
        for t in fam["tasks"]:
            name = t["task"]
            if name not in targets:
                raise ValueError("duplicate or unknown local task")
            targets.remove(name)
            selected = [x for x in t["history"] if x["round"] <= cap]
            if len(selected) > cap or any(x["task"] != name for x in selected):
                raise ValueError("local per-task cap exceeded or misattributed")
            [r] = [x for x in fam["reports"] if x["task"] == name and x["checkpoint"] == cap]
            if r["attempts"] != len(selected) or r["failures"] != sum(
                x["failed"] for x in selected
            ):
                raise ValueError("inconsistent discovery count")
            local.append(len(selected))
            bills.append(r["gpu_seconds"])
    combined = sum(local) + len(probes)
    total = math.fsum([fee, *bills])
    if (
        targets
        or combined != int(point["attempts"])
        or not math.isclose(fee, float(point["probe_seconds"]), rel_tol=1e-13)
        or not math.isclose(total, float(point["gpu_seconds"]), rel_tol=1e-13)
    ):
        raise ValueError("missing tasks or dropped trial charges")
    return dict(
        tasks=len(local),
        local=sum(local),
        maximum=max(local),
        calibration=len(probes),
        combined=combined,
        calibration_s=fee,
        local_with_checks_s=math.fsum(bills),
        total_worker_s=total,
    )


def build(path):
    if path.exists():
        raise FileExistsError("choose a fresh report file")
    split = read(ROOT / "protocols/split.json")
    root = f.check()
    points = {
        (r["profile"], int(r["seed"]), r["policy"], int(r["checkpoint"])): r
        for r in rows(f.OUT / "points.csv")
        if r["archive"] == "available"
    }
    grouped = defaultdict(list)
    for p, s, m in f.cells():
        run = evidence.episode((p, s, m), root)
        for c in f.CAPS:
            grouped[m, c].append(count(run, split, c, points.pop((p, s, m, c))))
    if points or len(grouped) != 51:
        raise ValueError("incomplete comparison")
    output = []
    for (m, c), group in sorted(grouped.items()):
        if len(group) != 23:
            raise ValueError("incomplete set of draws")
        item = dict(
            policy=m,
            checkpoint=c,
            draws=len(group),
            max_local_trials=max(x["maximum"] for x in group),
        )
        item.update(
            {k: sum(x[k] for x in group) for k in ("tasks", "local", "calibration", "combined")}
        )
        item.update(
            {
                k: math.fsum(x[k] for x in group)
                for k in ("calibration_s", "local_with_checks_s", "total_worker_s")
            }
        )
        output.append(item)
    path.parent.mkdir(parents=True, exist_ok=True)
    table(path, output)
    return output


def verify():
    with TemporaryDirectory(ignore_cleanup_errors=True) as temp:
        name = Path(temp) / "trials.csv"
        data = build(name)
        if name.read_bytes() != REPORT.read_bytes():
            raise ValueError("different per-task counts")
        return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    results = build(args.out) if args.out else verify()
    for r in results:
        if r["checkpoint"] == 16 and r["calibration"]:
            print(
                r["policy"],
                r["local"],
                r["calibration"],
                r["combined"],
                r["max_local_trials"],
                r["calibration_s"],
                r["total_worker_s"],
            )
