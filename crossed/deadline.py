"""Interrupt simulated search at a worker limit, keeping only complete checkpoints."""

from __future__ import annotations

import argparse
import math
from dataclasses import asdict, dataclass
from pathlib import Path

from atlas.archive import load_panel, store_panel
from atlas.core import SCHEDULES, atomic, digest, emit, file_hash, save
from atlas.metrics import numeric, suite
from atlas.policy import Prior, arms
from atlas.simulator import DESIGN, load_tasks
from challenge import runs, seal
from challenge.chooser import CAPS, Observation, paired_score, propose
from challenge.evaluate import mean_build_s
from followup.evaluate import archive
from scripts.recount import CONFIG
from scripts.report import table

from . import optimizer

NS = 10**9


@dataclass(frozen=True)
class Limit:
    worker_ns: int
    archive_uses: int | None = None

    def __post_init__(self):
        if type(self.worker_ns) is not int or self.worker_ns < 0:
            raise ValueError("expected a nonnegative integer worker limit")
        if self.archive_uses is not None and (
            type(self.archive_uses) is not int or self.archive_uses <= 0
        ):
            raise ValueError("expected a positive number of deployments")


def price(seconds, divisor=1):
    if not numeric(seconds) or seconds <= 0 or type(divisor) is not int or divisor < 1:
        raise ValueError("unpriced operation")
    a, b = seconds.as_integer_ratio()
    return -(-(a * NS) // (b * divisor))


class Expired(Exception):
    """Stop immediately. The interrupted operation yields no measurement."""


class Worker:
    """The simulator reveals each outcome only after a successful debit."""

    def __init__(self, limit):
        self.limit = limit
        self.spent = 0
        self.events = []
        self.per_task = {}
        self.stopped = None

    def take(self, phase, cap, task, code, operation):
        if self.stopped:
            raise ValueError("worker already stopped")
        global_room = self.limit.worker_ns - self.spent
        stage = CAPS.index(cap) if cap else 0
        maximum = DESIGN["simulation"]["gpu_seconds_per_task_caps"][stage] * NS
        room = maximum - self.per_task.get(task, 0)
        if room < 0:
            raise ValueError("task budget already exhausted")
        reservation = min(global_room, room)
        prefix = "task limit " if room < global_room else ""
        fields = dict(phase=phase, checkpoint=cap, task=task, code=code)
        if not reservation:
            self.stopped = dict(**fields, reason=prefix + "exhausted")
            raise Expired
        # An interruptible simulated operation can use up to the entire
        # remaining balance. The optimizer has no duration lookahead.
        raw = operation()
        required = price(raw["gpu_seconds"])
        if required > reservation:
            self.events.append(dict(**fields, paid_ns=reservation, outcome="cancelled"))
            self.spent += reservation
            self.per_task[task] = self.per_task.get(task, 0) + reservation
            self.stopped = dict(**fields, reason=prefix + "interrupted")
            raise Expired
        self.events.append(
            dict(
                **fields, paid_ns=required, outcome="failed" if raw.get("failed") else "ok", raw=raw
            )
        )
        self.spent += required
        self.per_task[task] = self.per_task.get(task, 0) + required
        return raw

    def prepare(self, sc, tasks):
        costs = []
        for t in tasks:
            prices = []
            for name in ("vendor", "compiled"):
                row = self.take(
                    "setup",
                    0,
                    t.id,
                    name,
                    lambda: dict(gpu_seconds=sc.compile_seconds(t, name, "setup")),
                )
                prices.append(row["gpu_seconds"])
            costs.append(sum(prices))
        return math.fsum(costs)


def incumbent(tasks):
    return [
        dict(task=t.id, offered=None, accepted=False, winner="incumbent", speed=1.0) for t in tasks
    ]


def discover(worker, sc, tasks, prior, plan, prefix, setup, memory):
    index = 0

    def buy(t, arm):
        nonlocal index
        if index == len(memory):
            raw = worker.take("search", prefix[-1], t.id, arm.code, lambda: sc.observe(t, arm)[1])
            if (raw["task"], raw["code"]) != (t.id, arm.code):
                raise ValueError("wrong discovery receipt")
            value = None if raw["failed"] else paired_score(raw["timing_us"])
            memory.append(Observation(arm.id, raw["gpu_seconds"], value))
        answer = memory[index]
        index += 1
        if answer.arm_id != arm.id:
            raise ValueError("search prefix changed")
        return answer

    proposal = propose(
        tasks, prior, plan, buy, setup_s=setup, mean_build_s=mean_build_s(), caps=prefix
    )
    if index != len(memory) or index != len(proposal["path"]):
        raise ValueError("lost prior purchases")
    return proposal


def confirm(worker, sc, tasks, allocation):
    stage = allocation["checkpoints"][-1]
    cap = stage["checkpoint"]
    decisions = incumbent(tasks)
    for task, row in zip(tasks, decisions, strict=True):
        code = stage["offers"][task.id]
        if code:
            arm = next(a for a in arms(task) if a.code == code)
            raw = worker.take(
                "confirmation", cap, task.id, code, lambda: sc.finalist(task, arm, cap)
            )
            if (raw["task"], raw["code"]) != (task.id, code) or type(raw["accepted"]) is not bool:
                raise ValueError("wrong gate receipt")
            row.update(offered=code)
            if raw["accepted"]:
                row.update(accepted=True, winner=code, speed=raw["speed"])
    return decisions


def simulate(sc, limit):
    tasks = load_tasks("test")
    worker = Worker(limit)
    sources, fee = archive()
    plan = runs.chosen()
    archive_ns = price(fee, limit.archive_uses) if limit.archive_uses else 0
    levels = []
    memory = []
    selected = incumbent(tasks)
    if archive_ns > limit.worker_ns:
        worker.stopped = dict(
            phase="archive", checkpoint=0, task=None, code=None, reason="archive unavailable"
        )
    else:
        worker.spent = archive_ns
        try:
            setup = worker.prepare(sc, tasks)
            prior = Prior(sources, sc.device)
            for i, cap in enumerate(CAPS):
                allocation = discover(worker, sc, tasks, prior, plan, CAPS[: i + 1], setup, memory)
                rows = confirm(worker, sc, tasks, allocation)
                levels.append(
                    dict(
                        checkpoint=cap,
                        paid_ns=worker.spent,
                        events=len(worker.events),
                        discovery=allocation,
                        decisions=rows,
                        **suite(rows, len(tasks)),
                    )
                )
                selected = rows
        except Expired:
            if worker.stopped is None:
                raise
    last = levels[-1] if levels else None
    archive_paid = archive_ns if archive_ns <= limit.worker_ns else 0
    if (
        worker.spent != archive_paid + sum(e["paid_ns"] for e in worker.events)
        or worker.spent > limit.worker_ns
    ):
        raise ValueError("simulated worker bill is inconsistent")
    receipt = dict(
        scope="serial simulation with instantaneous cancellation",
        gpu_action="keep",
        device=sc.name,
        seed=sc.seed,
        policy="budgeted",
        plan=asdict(plan),
        tokens=0,
        limit=asdict(limit),
        paid_ns=worker.spent,
        remaining_ns=limit.worker_ns - worker.spent,
        required_archive_ns=archive_ns,
        paid_archive_ns=archive_paid,
        returned_cap=last["checkpoint"] if last else 0,
        committed_ns=last["paid_ns"] if last else 0,
        after_checkpoint_ns=worker.spent - (last["paid_ns"] if last else 0),
        failures=sum(e["outcome"] == "failed" for e in worker.events),
        failed_ns=sum(e["paid_ns"] for e in worker.events if e["outcome"] == "failed"),
        cancelled_ns=sum(e["paid_ns"] for e in worker.events if e["outcome"] == "cancelled"),
        stopped=worker.stopped,
        **suite(selected, len(tasks)),
    )
    return dict(receipt=receipt, checkpoints=levels, events=worker.events, decisions=selected)


def export_files(trial):
    rows = []
    kernels = {}
    for t, r in zip(load_tasks("test"), trial["decisions"], strict=True):
        if r["task"] != t.id:
            raise ValueError("task order mismatch")
        row = dict(r, source=None, grid_x=None, block_x=None, gpu_action="keep")
        if r["accepted"]:
            code = r["winner"]
            name = t.op + "_" + code + ".cu"
            kernels[name] = emit(t.op, code)
            s = SCHEDULES[code]
            tile = s.width * s.block
            row.update(source=name, grid_x=(t.rows * t.cols + tile - 1) // tile, block_x=s.block)
        rows.append(row)
    return rows, kernels


def generate(spec, seed, limit, destination):
    if destination.exists():
        raise FileExistsError("provide a new destination")
    lock = seal.check()["root"]
    trial = simulate(optimizer.scenario(spec, seed), limit)
    decisions, kernels = export_files(trial)
    receipt = dict(trial["receipt"], spec=spec, search_lock=lock, trace=digest(trial))
    destination.mkdir(parents=True, exist_ok=False)
    store_panel(destination / "trace.json.gz", trial)
    for name, code in kernels.items():
        atomic(destination / "kernels" / name, code)
    table(destination / "decisions.csv", decisions)
    save(destination / "summary.json", receipt)
    return receipt


def verify(folder):
    from tempfile import TemporaryDirectory

    record = optimizer.parse(folder / "summary.json")
    with TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        reference = Path(tmp) / "check"
        rebuilt = generate(record["spec"], record["seed"], Limit(**record["limit"]), reference)
        if (
            digest(record) != digest(rebuilt)
            or digest(load_panel(folder / "trace.json.gz")) != rebuilt["trace"]
        ):
            raise ValueError("altered run or charge")

        def inventory(path):
            return {
                p.relative_to(path): file_hash(p)
                for p in path.rglob("*")
                if p.is_file() and p != path / "trace.json.gz"
            }

        if inventory(folder) != inventory(reference):
            raise ValueError("different decision or exported program")
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path, help="new campaign directory")
    mode.add_argument("--verify", type=Path, help="regenerate and check existing run")
    parser.add_argument("--device", type=Path, help="device descriptor as for python -m crossed")
    parser.add_argument("--seed", type=int)
    money = parser.add_mutually_exclusive_group()
    money.add_argument("--worker-ns", type=int, help="hard simulated worker ceiling in nanoseconds")
    money.add_argument(
        "--reference-ns",
        type=int,
        help="allow half the worker duration of this reference in nanoseconds",
    )
    parser.add_argument(
        "--uses", type=int, help="deployments sharing a new archive, omit for an existing archive"
    )
    args = parser.parse_args()
    if args.verify:
        if any(
            x is not None
            for x in (args.worker_ns, args.reference_ns, args.uses, args.device, args.seed)
        ):
            parser.error("verification uses the saved inputs")
        info = verify(args.verify)
    else:
        limit = args.worker_ns if args.reference_ns is None else args.reference_ns // 2
        if limit is None or limit < 0:
            parser.error("provide a nonnegative --worker-ns or --reference-ns")
        spec = optimizer.parse(args.device) if args.device else optimizer.STANDARD
        seed = args.seed if args.seed is not None else CONFIG["target_seed"]
        info = generate(spec, seed, Limit(limit, args.uses), args.out)
    print(
        f"Simulation returned cap {info['returned_cap']} with speed {info['speed']:.5f}x and {info['accepted']}/24 admissions."
    )
    print(
        f"Paid {info['paid_ns']} of {info['limit']['worker_ns']} worker-ns, "
        f"including {info['after_checkpoint_ns']} after the returned checkpoint. "
        f"Used {info['tokens']} model tokens."
    )
    stop = info["stopped"]
    if stop and stop["phase"] == "archive":
        print(
            f"Skipped search. The archive alone requires {info['required_archive_ns']} worker-ns."
        )
    elif stop:
        print(
            f"Worker {stop['reason']} during {stop['phase']} on {stop['task']} at {stop['code']}."
        )
    else:
        print("All checkpoints completed.")
    print("Physical decision is keep.")
