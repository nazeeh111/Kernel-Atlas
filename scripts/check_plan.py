"""Supply recorded rows to the stateless planner and check each returned ticket."""

from __future__ import annotations

import argparse
import csv
import itertools
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from atlas.core import ROOT, save
from portability.archive import TASKS, get
from portability.portfolio import CAPS, trials
from portability.predict import MODES
from portability.study import CALIBRATION, OFFERS, TEST
from scripts.portable_plan import STRATEGIES, Planner


def require(ok, why):
    if not ok:
        raise ValueError(why)


def observe(jobs, rows):
    result = []
    for job in jobs:
        t = rows[job["op"]][job["index"]]
        if t is None:
            raise ValueError("unexpected observation")
        result.append(
            dict(
                ticket=job["ticket"], **({"duration": t} if t > 0 else {"failed": True})
            )
        )
    return result


def replay(example=None):
    planner = Planner()
    data = get(TEST)["rows"]
    probes = get(CALIBRATION)["rows"]
    issued = get(OFFERS)
    require(issued["lock"] == planner.lock, "plan drift")
    with (ROOT / "results/portability/decisions.csv").open(newline="") as f:
        rows = {
            (r["regime"], r["device"], r["op"], r["rule"], int(r["cap"])): r
            for r in csv.DictReader(f)
            if r["rule"] in STRATEGIES
        }
    requests = paid = failures = 0
    devices = planner.fits["familiar"].targets
    for device in devices:
        i = device["id"]
        for mode, rule, cap in itertools.product(MODES, STRATEGIES, CAPS):
            req = {
                "device": {k: device[k] for k in ("vendor", "cu", "mhz")},
                "regime": mode,
                "strategy": rule,
                "budget": cap,
                "observations": [],
            }
            orders = issued["portfolios"][mode][i]
            reply = planner(req)
            requests += 1
            if reply["phase"] == "calibrate":
                require(len(reply["next"]) == 6, "calibration count")
                req["observations"] = observe(reply["next"], probes[i])
                if (
                    i == devices[0]["id"]
                    and mode == "familiar"
                    and rule == "probes"
                    and cap == 24
                    and example
                ):
                    save(example, req)
                reply = planner(req)
            require(reply["phase"] == "compare", "no local phase")
            for family in TASKS:
                actual = [q["index"] for q in reply["next"] if q["op"] == family]
                expected = orders[family]
                require(
                    actual == [expected["reference"], *trials(expected, rule, cap)],
                    "order drift",
                )
            req["observations"] += observe(reply["next"], data[i])
            done = planner(req)
            require(
                done["phase"] == "complete"
                and done["paid"] == cap
                and done["remaining"] == 0
                and not done["next"]
                and done["generated_coverage"] is None
                and done["gpu_hours"] is None
                and done["gpu_action"] == "keep",
                "invalid closure",
            )
            paid += done["paid"]
            failures += done["failed"]
            for op in TASKS:
                row = rows.pop((mode, i, op, rule, cap))
                result = done["results"][op]
                require(
                    row["route"] == done["route"]
                    and int(row["selected"]) == result["index"]
                    and int(row["reference"]) == result["reference"]
                    and (row["admitted"] == "True")
                    == (result["next"] == "independent_verification")
                    and math.isclose(
                        result["screen_ratio"], float(row["speed"]), rel_tol=1e-12
                    ),
                    "difference from historical replay",
                )
    require(not rows, "missing decision")
    return {
        "lock": planner.lock,
        "profiles": len(devices),
        "requests": requests,
        "task_results": requests * len(TASKS),
        "logical_tickets": paid,
        "charged_failures": failures,
        "gpu_action": "keep",
        "scope": "post-study API check against the historical orders",
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--example", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    report = replay(args.example)
    if args.out:
        save(args.out, report)
    print(report)
