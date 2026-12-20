"""Reprice successful repeat builds in the two fixed cap-16 trajectories.

This changes only the assumed discovery build price. Gate rebuilds, failures
and all real charges remain in the original ledger. See build_reuse.md.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from fractions import Fraction as F
from functools import lru_cache
from hashlib import sha256
from math import ceil, prod
from pathlib import Path
from tempfile import TemporaryDirectory

from atlas.core import ROOT, digest, emit, read, save
from scripts.recount import close, require
from scripts.report import table
from stability.inputs import table as rows

from . import frame, readback
from .evidence import episode

PAIR = ("budgeted", "portfolio")
RULES = ("worker", "shared")
OUT = ROOT / "results/build-reuse"
STAGES = ROOT / "results/crossed-costs/stages.csv"
CAP = 16


@lru_cache(maxsize=126)
def source(op, code):
    return sha256(emit(op, code).encode()).hexdigest()


def ordered(run):
    """First successful submission within a key, in the frozen search order."""
    mode = run["policy"]
    require(mode in PAIR and not run["probes"], "unexpected policy or off-task purchase")
    trials = []
    for family in run["families"]:
        for cap in frame.CAPS:
            for task in family["tasks"]:
                for j, event in enumerate(task["history"]):
                    if event["round"] != cap:
                        continue
                    require(
                        event["worker"] == (0 if mode == "budgeted" else j % 4)
                        and type(event["worker"]) is int
                        and event["task"] == task["task"]
                        and event["task"].split("-")[0] == family["op"],
                        "wrong worker, operator or task",
                    )
                    trials.append(event)
    if mode == "budgeted":
        trials.sort(key=lambda e: e["sequence"])
        for i, (e, choice) in enumerate(zip(trials, run["allocation"]["path"], strict=True)):
            require(
                (e["sequence"], e["task"], e["code"], e["round"])
                == (i, choice["task"], choice["code"], choice["checkpoint"]),
                "different allocation order",
            )
    return trials


def eligible(trials, rule):
    """Sum only later successful build prices, with conservative order bounds."""
    require(rule in RULES, "unknown sharing rule")
    groups = defaultdict(list)
    for t in trials:
        if t["failed"]:
            continue
        key = source(t["task"].split("-")[0], t["code"])
        worker = t["worker"] if rule == "worker" else None
        groups[key, worker].append((t["round"], F(t["compile_s"])))
    matches = 0
    value = low = high = F(0)
    for ordered_prices in groups.values():
        stages = [c for c, _ in ordered_prices]
        require(stages == sorted(stages), "later checkpoint used before an earlier one")
        first_cap, first = ordered_prices[0]
        options = [v for c, v in ordered_prices if c == first_cap]
        total = sum(v for _, v in ordered_prices)
        matches += len(ordered_prices) - 1
        value += total - first
        low += total - max(options)
        high += total - min(options)
    require(0 <= low <= value <= high, "invalid price interval")
    return dict(
        paid_first=len(groups), repeats=matches, repeat_s=value, min_repeat_s=low, max_repeat_s=high
    )


def history(cell, lock, stage):
    parent, _, device = frame.locate(*cell)
    run = episode(cell, lock)
    require((run["seed"], run["policy"], run["device"]) == (*cell[1:], device), "wrong run")
    point = readback.price(run, parent)[CAP]
    trials = ordered(run)
    for key, name in (
        ("gpu_seconds", "target_worker_s"),
        ("tokens", "logical_tokens"),
        ("attempts", "attempts"),
        ("failed", "failures"),
        ("source_seconds", "source_s"),
    ):
        close(point[key], float(stage[name]), "changed " + name)
    require(
        len(trials) == point["attempts"]
        and len({(e["task"], e["code"]) for e in trials}) == len(trials),
        "duplicate or missing trial",
    )
    prices = sum(F(e["compile_s"]) for e in trials)
    failed = sum(F(e["compile_s"]) for e in trials if e["failed"])
    close(float(prices), float(stage["discovery_build_s"]), "wrong build total")
    close(float(failed), float(stage["failed_build_s_included"]), "missing failures")
    base = dict(
        attempts=len(trials),
        failures=point["failed"],
        failed_s=failed,
        build_s=prices,
        worker_s=F(float(stage["target_worker_s"])),
        source_s=F(float(stage["source_s"])),
        tokens=point["tokens"],
        speed=F(point["speed"]),
        admitted=point["accepted"],
    )
    check = digest(
        [
            [
                e["task"],
                e["code"],
                e["round"],
                e["worker"],
                e["failed"],
                e["compile_s"],
                source(e["task"].split("-")[0], e["code"]),
            ]
            for e in trials
        ]
    )
    report = {}
    for rule in RULES:
        data = eligible(trials, rule)
        require(
            data["repeats"] + data["paid_first"] + base["failures"] == len(trials)
            and data["max_repeat_s"] <= prices - failed < base["worker_s"],
            "inconsistent deductions",
        )
        report[rule] = {**base, **data}
    return check, report


def aggregate(entries):
    return {
        key: prod(x[key] for x in entries) if key == "speed" else sum(x[key] for x in entries)
        for key in entries[0]
    }


def half_limit(a, b):
    """The original pair must pass. At a tie the worker condition still holds."""
    slack = b["worker_s"] - 2 * a["worker_s"]
    loss = b["repeat_s"] - 2 * a["repeat_s"]
    require(slack >= 0, "the original worker test failed")
    return F(1) if loss <= slack else F(slack) / loss


def compare(a, b, discount):
    h = F(discount)
    require(0 <= h <= 1, "discount must be in [0, 1]")

    def price(p, key="repeat_s"):
        return p["worker_s"] - h * p[key]

    other = (
        a["speed"] >= b["speed"]
        and a["admitted"] >= b["admitted"]
        and 2 * a["tokens"] <= b["tokens"]
    )
    ok = 2 * price(a) <= price(b)
    cutoff = half_limit(a, b)
    lower = price(a, "max_repeat_s") / price(b, "min_repeat_s")
    upper = price(a, "min_repeat_s") / price(b, "max_repeat_s")
    ratio = price(a) / price(b)
    require(0 < lower <= ratio <= upper and ok == (h <= cutoff), "wrong discount boundary")
    margin = price(b) - 2 * price(a)
    archive = 2 * a["source_s"] - b["source_s"]
    require(archive > 0, "source charge must be positive")
    return dict(
        ratio=float(ratio),
        worker_pass=ok,
        joint=other and ok,
        order_lower=float(lower),
        order_upper=float(upper),
        upper_meets_half=2 * upper <= 1,
        lower_meets_half=2 * lower <= 1,
        largest_discount=float(cutoff),
        exact_boundary=str(cutoff),
        min_archive_uses=ceil(archive / margin) if margin > 0 else None,
    )


def priced(pairs, h):
    decisions = [compare(a, b, h) for a, b in pairs]
    a, b = (aggregate(list(column)) for column in zip(*pairs, strict=True))
    result = compare(a, b, h)
    for name, data in zip(PAIR, (a, b), strict=True):
        result[name + "_mean_s"] = float((data["worker_s"] - h * data["repeat_s"]) / len(pairs))
    result.update(
        discount=float(h),
        worker_passes=sum(x["worker_pass"] for x in decisions),
        joint_passes=sum(x["joint"] for x in decisions),
    )
    return result


def run():
    lock = frame.check()
    stage = {}
    for r in rows(STAGES):
        if int(r["checkpoint"]) == CAP and r["policy"] in PAIR:
            key = r["profile"], int(r["seed"]), r["policy"]
            require(key not in stage, "duplicate bill")
            stage[key] = r
    require(set(stage) == {(*d, m) for d in frame.DRAWS for m in PAIR}, "incomplete fixed pair")
    grid = {rule: [] for rule in RULES}
    detail = []
    for profile, seed in frame.DRAWS:
        one = {}
        for mode in PAIR:
            cell = profile, seed, mode
            check, one[mode] = history(cell, lock, stage[cell])
            for rule in RULES:
                values = one[mode][rule]
                detail.append(
                    dict(
                        profile=profile,
                        seed=seed,
                        policy=mode,
                        sharing=rule,
                        **{k: float(v) if isinstance(v, F) else v for k, v in values.items()},
                        path_sha256=check,
                    )
                )
        for rule in RULES:
            grid[rule].append(tuple(one[m][rule] for m in PAIR))
    data = dict(
        scope="Simulation sensitivity with a prepaid archive and unchanged nominations",
        matrix=lock,
        checkpoint=CAP,
        draws=len(frame.DRAWS),
        policies=list(PAIR),
        hardware="keep",
        comparisons={},
    )
    by_draw = []
    for rule, pairs in grid.items():
        for (profile, seed), (a, b) in zip(frame.DRAWS, pairs, strict=True):
            by_draw.append(dict(profile=profile, seed=seed, sharing=rule, **compare(a, b, F(1))))
        costs = {
            name: priced(pairs, h)
            for name, h in (("original", F(0)), ("half", F(1, 2)), ("full", F(1)))
        }
        require(
            costs["original"]["joint"] and costs["original"]["joint_passes"] == 16,
            "original result changed",
        )
        for name, column in zip(PAIR, zip(*pairs, strict=True), strict=True):
            total = aggregate(list(column))
            costs[name] = {
                k: float(v) if isinstance(v, F) else v
                for k, v in total.items()
                if k not in ("speed", "source_s")
            }
        data["comparisons"][rule] = costs
    return data, detail, by_draw, grid


def check_tables(out, detail, by_draw):
    # CSV encodes an unattainable archive threshold as the empty field.
    with TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        for name, records in (("charges.csv", detail), ("pairs.csv", by_draw)):
            reference = Path(tmp) / name
            table(reference, records)
            require(reference.read_bytes() == (out / name).read_bytes(), "changed " + name)


def fraction(value):
    try:
        return F(value)
    except (ValueError, ZeroDivisionError) as exc:
        raise argparse.ArgumentTypeError("expected a finite fraction") from exc


def verify(out=OUT, *, create=False, discount=None):
    data, detail, by_draw, grid = run()
    if create:
        out.mkdir(parents=True, exist_ok=False)
        table(out / "charges.csv", detail)
        table(out / "pairs.csv", by_draw)
        save(out / "summary.json", data)
    check_tables(out, detail, by_draw)
    require(digest(read(out / "summary.json")) == digest(data), "changed build sensitivity")
    if discount is not None:
        return {rule: priced(grid[rule], discount) for rule in RULES}
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, help="write to a fresh directory instead of checking published results"
    )
    parser.add_argument(
        "--discount",
        type=fraction,
        help="fraction of eligible repeat charges removed, between 0 and 1",
    )
    args = parser.parse_args()
    if args.discount is not None and not 0 <= args.discount <= 1:
        parser.error("discount must be between 0 and 1")
    if args.out and args.out.exists():
        parser.error("choose a fresh directory")
    print(
        json.dumps(verify(args.out or OUT, create=bool(args.out), discount=args.discount), indent=2)
    )
