"""Recalculate the cap-16 comparison from published task and resource records.

This fast path checks accounting and source identities. Use scripts/artifact.py
for the full raw timing, compilation receipt, search and sampling checks.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import statistics as st
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
POOL = ("minimal", "portfolio", "evolution", "oe_database")
POLICY = "budgeted"
PRICE = (
    "preparation_s",
    "discovery_build_s",
    "discovery_launch_s",
    "confirmation_build_s",
    "confirmation_launch_s",
    "score_s",
)


def require(ok, label):
    if not ok:
        raise ValueError(label)


def rows(path):
    with path.open(newline="") as src:
        return list(csv.DictReader(src))


def read(path):
    return json.loads(path.read_bytes())


def key(row):
    return row["profile"], int(row["seed"]), row["policy"]


def reconciles(x, y):
    return (
        math.isfinite(x) and math.isfinite(y) and math.isclose(x, y, rel_tol=1e-13, abs_tol=1e-12)
    )


def charges(stage, workers):
    amount = float(stage["target_worker_s"])
    n = int(stage["worker_ids"])
    fees = [float(stage[k]) for k in PRICE]
    require(
        n == (4 if stage["policy"] == "portfolio" else 1)
        and sorted(int(w["worker"]) for w in workers) == list(range(n)),
        "worker identities",
    )
    require(min(fees) >= 0 and amount > 0 and reconciles(math.fsum(fees), amount), "stage charges")
    require(
        all(
            float(x["target_worker_s"]) > 0
            and 0 <= float(x["failed_s"]) <= float(x["target_worker_s"])
            for x in workers
        ),
        "worker bill",
    )
    require(
        reconciles(math.fsum(float(x["target_worker_s"]) for x in workers), amount)
        and reconciles(
            math.fsum(float(x["failed_s"]) for x in workers),
            float(stage["failed_build_s_included"]),
        )
        and sum(int(x["failed"]) for x in workers) == int(stage["failures"]),
        "missing or extra work",
    )
    prompt, sampled, reasoning, tokens, restart, total = (
        int(stage[k])
        for k in (
            "input_tokens",
            "sampled_including_eos",
            "reasoning_in_sampled",
            "logical_tokens",
            "restart_and_reserve_tokens",
            "with_restarts_and_reserves",
        )
    )
    require(
        min(prompt, restart, reasoning) >= 0
        and reasoning <= sampled
        and prompt + sampled == tokens
        and tokens + restart == total,
        "model accounting",
    )
    return amount, tokens, restart


def records(root):
    folder = root / "results/crossed"
    prices = root / "results/crossed-costs"
    tasks = {r["id"] for r in read(root / "protocols/split.json")["test"]}
    require(len(tasks) == 24, "task universe")
    with gzip.open(folder / "decisions.json.gz") as stream:
        choices = json.load(stream)
    decisions = defaultdict(dict)
    for row in choices:
        panel = decisions[key(row)]
        t = row["task"]
        require(t in tasks and t not in panel and row["checkpoint"] == 16, "unexpected task")
        require(
            type(row["accepted"]) is bool and math.isfinite(row["speed"]) and row["speed"] > 0,
            "invalid score",
        )
        if row["accepted"]:
            require(
                row["offered"] == row["winner"] and row["winner"] not in ("incumbent", None),
                "invalid admission",
            )
        else:
            require(row["winner"] == "incumbent" and row["speed"] == 1, "invalid fallback")
        panel[t] = row
    workers = defaultdict(list)
    for x in rows(prices / "workers.csv"):
        if x["checkpoint"] == "16":
            workers[key(x)].append(x)
    stages = [x for x in rows(prices / "stages.csv") if x["checkpoint"] == "16"]
    primary = [
        x
        for x in rows(folder / "points.csv")
        if x["archive"] == "available" and x["checkpoint"] == "16"
    ]
    expected = {key(r): r for r in primary}
    require(
        len(primary) == len(stages) == len(expected) == len(decisions) == 391, "incomplete run list"
    )
    charges_by_policy = {}
    for stage in stages:
        identity = key(stage)
        emitted = expected.pop(identity)
        panel = decisions[identity]
        require(set(panel) == tasks, "incomplete task list")
        amount, tokens, extra = charges(stage, workers.pop(identity))
        speed = math.exp(st.fmean(math.log(r["speed"]) for r in panel.values()))
        admitted = sum(r["accepted"] for r in panel.values())
        require(
            speed == float(emitted["speed"])
            and admitted == int(emitted["accepted"])
            and reconciles(amount, float(emitted["gpu_seconds"]))
            and tokens == int(emitted["tokens"])
            and reconciles(float(stage["source_s"]), float(emitted["source_seconds"]))
            and int(stage["failures"]) == int(emitted["failed"]),
            "checkpoint mismatch",
        )
        charges_by_policy[identity] = dict(
            speed=speed,
            accepted=admitted,
            worker=float(emitted["gpu_seconds"]),
            source=float(emitted["source_seconds"]),
            tokens=tokens,
            extra=extra,
        )
    require(not expected and not workers, "unused ledger entries")
    return decisions, charges_by_policy


def programs(root, decisions):
    folder = root / "examples/crossed"
    meta = read(folder / "manifest.json")
    files = meta["files"]
    for name, expected in files.items():
        require(
            Path(name).name == name
            and not (folder / name).is_symlink()
            and sha256((folder / name).read_bytes()).hexdigest() == expected,
            "different CUDA source or selection table",
        )
    remaining = {
        (p, s, t): row for (p, s, m), g in decisions.items() if m == POLICY for t, row in g.items()
    }
    require(len(remaining) == 552 and meta["gpu_action"] == "keep", "export count or action")
    used = set()
    for line in rows(folder / "selections.csv"):
        row = remaining.pop((line["profile"], int(line["seed"]), line["task"]))
        require(
            line["simulated_selection"] == row["winner"]
            and line["gpu_action"] == "keep"
            and float(line["simulated_speed"]) == row["speed"],
            "export decision",
        )
        if row["accepted"]:
            name = row["op"] + "_" + row["winner"] + ".cu"
            require(line["source"] == name and line["sha256"] == files[name], "unbound program")
            used.add(name)
        else:
            require(not line["source"] and not line["sha256"], "source for fallback")
    require(not remaining and used | {"selections.csv"} == set(files), "incomplete export")
    return len(used)


def result(root=ROOT, *, uses=None, equal_profiles=False):
    if uses is not None and (type(uses) is not int or uses < 1):
        raise ValueError("use a positive deployment count")
    decisions, point = records(root)
    count = programs(root, decisions)
    draws = sorted((p, s) for p, s, m in point if m == POLICY)
    profiles = Counter(p for p, s in draws)
    require(
        profiles == {"H100": 12, "RTX 4090": 3, "B200": 4, "RTX PRO 6000": 4}, "draw distribution"
    )
    weights = [12 // profiles[p] if equal_profiles else 1 for p, s in draws]

    def billed(x):
        return x["worker"] + (x["source"] / uses if uses else 0.0)

    def mean(method):
        panel = [point[p, s, method] for p, s in draws]
        return dict(
            speed=math.exp(st.fmean([math.log(x["speed"]) for x in panel], weights=weights)),
            admissions=sum(x["accepted"] for x in panel),
            coverage=st.fmean([x["accepted"] for x in panel], weights=weights) / 24,
            worker_s=st.fmean([billed(x) for x in panel], weights=weights),
            tokens=st.fmean([x["tokens"] for x in panel], weights=weights),
        )

    scores = {m: mean(m) for m in (POLICY, *POOL)}
    winner = max(
        POOL, key=lambda m: (scores[m]["speed"], scores[m]["coverage"], -scores[m]["worker_s"])
    )
    a, b = scores[POLICY], scores[winner]
    flags = dict(
        speed=a["speed"] >= b["speed"],
        coverage=a["coverage"] >= b["coverage"],
        half_time=2 * a["worker_s"] <= b["worker_s"],
        half_tokens=2 * a["tokens"] <= b["tokens"],
    )
    passes = 0
    for p, s in draws:
        x, y = point[p, s, POLICY], point[p, s, winner]
        passes += (
            x["speed"] >= y["speed"]
            and x["accepted"] >= y["accepted"]
            and 2 * billed(x) <= billed(y)
            and 2 * x["tokens"] <= y["tokens"]
        )
    summary = read(root / "results/crossed/summary.json")
    original = summary["uncertainty"]["profile" if equal_profiles else "draw"]
    require(winner == original["winner"], "different comparator")
    for name, computed in scores.items():
        target = original["estimates"][name]
        expected = target["gpu_seconds"] + (target["source_seconds"] / uses if uses else 0.0)
        require(
            reconciles(computed["speed"], target["speed"])
            and reconciles(computed["worker_s"], expected)
            and reconciles(computed["tokens"], target["tokens"])
            and reconciles(computed["coverage"], target["accepted"] / 24)
            and computed["admissions"] == summary["goals"]["by_policy"][name]["admitted"],
            "different operating point",
        )
    if uses in (None, 1, 10, 100):
        reference = summary["goals"][str(uses or "available")]["by_agent"][winner]
        require(reference["joint"] == passes, "different number of passes")
    if uses in (None, 1):
        require(
            original["cold" if uses else "warm"][winner]["joint"] == all(flags.values()),
            "different verdict",
        )
    extra = sum(x["extra"] for x in point.values())
    logical = sum(x["tokens"] for x in point.values())
    account = read(root / "results/crossed-costs/summary.json")["interruptions"]
    require(
        logical == account["target_logical_tokens"]
        and logical + extra == account["targets_with_restart_replays_and_reserves"],
        "missing restart or reserve",
    )
    return dict(
        scope="simulation at cap 16",
        gpu_action="keep",
        archive_uses=uses,
        weighting="profile" if equal_profiles else "draw",
        fixed_agent=winner,
        candidate=a,
        reference=b,
        verified_task_records=sum(map(len, decisions.values())),
        emitted_programs=count,
        target_logical_tokens=logical,
        restart_replays_and_reserves=extra,
        aggregate=flags,
        joint=all(flags.values()),
        passes=passes,
        draws=len(draws),
        worker_ratio=a["worker_s"] / b["worker_s"],
        speed_ratio=a["speed"] / b["speed"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--uses", type=int, help="charge one archive shared across this many deployments"
    )
    parser.add_argument(
        "--equal-profiles", action="store_true", help="give each of the four profiles equal weight"
    )
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    answer = result(uses=args.uses, equal_profiles=args.equal_profiles)
    if args.json:
        print(json.dumps(answer, sort_keys=True, indent=2, allow_nan=False))
    else:
        archive = (
            "Archive already available."
            if args.uses is None
            else f"Charging 1/{args.uses} of source construction."
        )
        print(f"Cap 16 simulation, equal {answer['weighting']} weights. {archive}")
        for name, values in (
            ("budgeted", answer["candidate"]),
            (answer["fixed_agent"], answer["reference"]),
        ):
            print(
                f"{name:12} {values['speed']:.5f}x  {values['coverage']:.2%} coverage  {values['worker_s']:.2f} worker-s  {values['tokens']:.2f} tokens"
            )
        print(
            f"Aggregate {'pass' if answer['joint'] else 'miss'}. {answer['passes']}/23 paired passes."
        )
        print(
            f"Checked {answer['verified_task_records']:,} decisions and {answer['emitted_programs']} CUDA files. Physical action is keep."
        )
