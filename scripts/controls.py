"""Post-freeze upstream comparisons on the same, already opened simulation.

This supplemental study cannot replace the locked primary comparator.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from atlas.archive import load_panel, store_panel
from atlas.checks import (
    equivalent,
    rebuild_jobs,
    receipt_check,
    validate_accounting,
    verify_rebuilds,
)
from atlas.core import OPS, ROOT, SCHEDULES, atomic, digest, file_hash, read, save
from atlas.experiment import SOURCE, flatten, point
from atlas.freeze import verify
from atlas.ir import confirm
from atlas.model import Model
from atlas.policy import arms
from atlas.search import CAPS
from atlas.simulator import DESIGN, Scenario, load_tasks
from scripts.ptx import inspect as ptx_checks
from scripts.strategies import METHODS, activate

PATHS = [
    "scripts/controls.py",
    "scripts/strategies.py",
    "scripts/strategy_sources.py",
    "supplements/modules.json",
    "supplements/design.md",
]
LOCK = ROOT / "supplements/lock.json"
SEED = DESIGN["target_seed"]
TARGET = "H100"


def binding():
    return dict(
        primary=verify()["root"],
        files={entry: file_hash(ROOT / entry) for entry in PATHS},
        policies=list(METHODS),
        seed=SEED,
        device=TARGET,
        objective="diagnostic",
    )


def open_scenario():
    spec = binding()
    equivalent(spec, read(LOCK))
    return Scenario(TARGET, SEED, load_panel(SOURCE)["calibration"])


def validate_order(order, tasks, mode):
    expected = {t.id for t in tasks}
    if set(order["orders"]) != expected or set(order["decisions"]) != expected:
        raise ValueError("wrong family")
    for task in tasks:
        order_t = order["orders"][task.id]
        sequence = order["decisions"][task.id]
        if mode == "kt_mls":
            line = list(dict.fromkeys(sequence))
        else:
            line = [s["code"] for s in sequence]
        if not (
            len(order_t) == len(set(order_t)) == CAPS[-1]
            and set(order_t) <= set(SCHEDULES)
            and order_t == line
        ):
            raise ValueError("incomplete or non-unique trial sequence")
    for stage, cap in enumerate(CAPS):
        events = [c for c in order["requests"] if c["checkpoint"] <= cap]
        budget = DESIGN["simulation"]["token_caps_per_family"][stage]
        if sum(c["tokens"] for c in events) > budget:
            raise ValueError("family token budget exceeded")
    if [c["checkpoint"] for c in order["requests"]] != (CAPS if mode == "oe_database" else []):
        raise ValueError("missing proposal meter")


def score(scenario, tasks, mode, order):
    """Re-evaluate committed orders. No admission result can affect search."""
    validate_order(order, tasks, mode)
    records = []
    reports = []
    prep = {}
    for t in tasks:
        actions = {a.code: a for a in arms(t)}
        prep[t.id] = charged = sum(
            scenario.compile_seconds(t, base, "setup") for base in ("vendor", "compiled")
        )
        history, confirmations = [], []
        best = None
        for stage, cap in enumerate(CAPS):
            limit = DESIGN["simulation"]["gpu_seconds_per_task_caps"][stage]
            for code in order["orders"][t.id][len(history) : cap]:
                if charged + 10.1 > limit:
                    raise ValueError("insufficient confirmation reserve")
                arm = actions[code]
                label, event = scenario.observe(t, arm)
                event.update(action="retune", reason=mode, round=cap, worker=0)
                history.append(event)
                charged += event["gpu_seconds"]
                if label and (best is None or label.log_gain > best.log_gain):
                    best = label
            result = None
            if best and best.log_gain > 0:
                result = scenario.finalist(t, best.arm, cap)
                result["checkpoint"] = cap
                confirmations.append(result)
                charged += result["gpu_seconds"]
            if charged > limit:
                raise ValueError("worker limit exceeded")
            accept = bool(result and result["accepted"])
            reports.append(
                dict(
                    task=t.id,
                    op=t.op,
                    category=t.category,
                    split=t.split,
                    checkpoint=cap,
                    attempts=len(history),
                    failures=sum(e["failed"] for e in history),
                    gpu_seconds=charged,
                    stopped=None,
                    accepted=accept,
                    discovery_pick=best.arm.code if best else None,
                    offered=result["code"] if result else None,
                    winner=result["code"] if accept else "incumbent",
                    speed=result["speed"] if accept else 1.0,
                )
            )
        records.append(dict(task=t.id, history=history, confirmations=confirmations))
    return dict(
        op=tasks[0].op,
        mode=mode,
        preparation=prep,
        requests=order["requests"],
        tasks=records,
        reports=reports,
        order=order,
    )


def generate_order(scenario, tasks, mode, model):
    bought = {t.id: [] for t in tasks}

    def observe(t, code):
        log = bought[t.id]
        if code in log or len(log) >= CAPS[-1] or t not in tasks:
            raise ValueError("invalid or repeated discovery")
        log.append(code)
        arm = next(a for a in arms(t) if a.code == code)
        _, event = scenario.observe(t, arm)
        return event.get("gain", 0.0)

    seed = SEED + 100 * OPS.index(tasks[0].op)
    order = METHODS[mode](tasks, observe, model, TARGET, seed)
    equivalent(bought, order["orders"])
    return order


def collect(mode, families, directory):
    run = dict(
        policy=mode,
        device=TARGET,
        seed=SEED,
        source_s=0.0,
        probes=[],
        families=families,
        kind="supplemental simulation",
        binding=file_hash(LOCK),
    )
    # The frozen accounting functions know two billing schemas here, a
    # 3-call evolutionary prompt schedule and a zero-call classical tuner.
    bill = dict(run, policy="evolution" if mode == "oe_database" else "autotune")
    validate_accounting(bill)
    keys = receipt_check(bill, directory)
    points = [dict(point(bill, cap), policy=mode) for cap in CAPS]
    return run, points, keys


def tasks_for(op):
    return [task for task in load_tasks("test") if task.op == op]


def search(args):
    scenario = open_scenario()
    activate(args.modules)
    meter = Model(args.meter, args.llama, args.gguf)
    for mode in METHODS:
        families = []
        for op in OPS:
            tasks = tasks_for(op)
            path = args.work / mode / (op + ".json")
            if path.exists():
                job = read(path)
                if job["lock"] != file_hash(LOCK):
                    raise ValueError("stale work directory")
                order = job["order"]
            else:
                order = generate_order(scenario, tasks, mode, meter)
                save(path, dict(lock=file_hash(LOCK), order=order))
            families.append(score(scenario, tasks, mode, order))
            print(mode, op, "checkpointed", flush=True)
        run, points, keys = collect(mode, families, args.meter)
        for key in sorted(keys):
            receipt = read(args.meter / (key + ".json"))
            save(args.out / "receipts" / (key + ".json"), receipt)
        store_panel(args.out / f"{mode}.json.gz", run)
        for row in points:
            print(
                mode,
                *(row[k] for k in ("checkpoint", "speed", "accepted", "gpu_seconds", "tokens")),
                flush=True,
            )


def read_runs(path, modules=None):
    scenario = open_scenario()
    if modules:
        activate(modules)
    meter = Model(path / "receipts")
    runs, points, billed = [], [], set()
    for mode in METHODS:
        trial = load_panel(path / f"{mode}.json.gz")
        families = []
        for op, block in zip(OPS, trial["families"], strict=True):
            tasks = tasks_for(op)
            proposals = block["order"]
            if modules:
                equivalent(generate_order(scenario, tasks, mode, meter), proposals)
            families.append(score(scenario, tasks, mode, proposals))
        run, details, keys = collect(mode, families, meter.folder)
        equivalent(run, trial)
        runs.append(run)
        points.extend(details)
        billed.update(keys)
    if billed != {p.stem for p in meter.folder.glob("*.json")}:
        raise ValueError("unbilled or missing supplemental call")
    return runs, points


def rebuild(args):
    runs, _ = read_runs(args.traces)
    for cap in CAPS:
        pairs, extra = rebuild_jobs(runs, cap)
        path = args.traces / "rebuilds" / f"checkpoint-{cap}.json.gz"
        if path.exists():
            print(cap, "checking saved rebuild below", flush=True)
            continue
        seed = DESIGN["host_test_seed"] + cap * 100
        work = args.work / f"checkpoint-{cap}"
        job = digest(
            [verify()["root"], "test", cap, pairs, [(t.id, code, s) for t, code, s, _, _ in extra]]
        )
        proof = confirm(pairs, seed, work, extra, args.llc)
        source = (work / "kernels.ptx").read_text()
        proof["assembly"] = ptx_checks(source, pairs, seed + 9000)
        atomic(path.parent / f"checkpoint-{cap}.ptx", source)
        store_panel(path, dict(request=job, pairs=pairs, proof=proof, digest=digest(proof)))
        print(cap, len(pairs), "distinct schedules", len(extra), "full sizes", flush=True)
    verify_rebuilds(runs, args.traces / "rebuilds")


def report(args):
    from atlas.analysis import bounds

    runs, points = read_runs(args.traces, args.modules)
    folder = args.traces / "rebuilds"
    checks = verify_rebuilds(runs, folder)
    for cap in CAPS:
        stored = load_panel(folder / f"checkpoint-{cap}.json.gz")
        proof = stored["proof"]
        if proof["build"]["ptx"] != proof["assembly"]["sha256"]:
            raise ValueError("unbound assembly")
        if args.modules:
            source = (folder / f"checkpoint-{cap}.ptx").read_text()
            equivalent(ptx_checks(source, stored["pairs"], proof["seed"] + 9000), proof["assembly"])
    primary = load_panel(ROOT / "traces/test/atlas.json.gz")
    intervals = {run["policy"]: bounds(flatten(primary, 8), flatten(run, 16)) for run in runs}
    save(
        args.out,
        dict(
            points=points,
            rebuilds=checks,
            paired=intervals,
            study="post-freeze simulation",
            primary_unchanged=True,
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("bind")
    run = sub.add_parser("search")
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--work", type=Path, required=True)
    run.add_argument("--meter", type=Path, required=True)
    run.add_argument("--modules", type=Path, required=True)
    run.add_argument("--llama")
    run.add_argument("--gguf")
    build = sub.add_parser("rebuild")
    build.add_argument("--traces", type=Path, required=True)
    build.add_argument("--work", type=Path, required=True)
    build.add_argument("--llc", type=Path, required=True)
    check = sub.add_parser("report")
    check.add_argument("--traces", type=Path, required=True)
    check.add_argument("--out", type=Path, required=True)
    check.add_argument("--modules", type=Path)
    args = parser.parse_args()
    if args.cmd == "bind":
        if LOCK.exists():
            raise ValueError("supplement already bound")
        save(LOCK, binding())
    else:
        {"search": search, "report": report, "rebuild": rebuild}[args.cmd](args)


if __name__ == "__main__":
    main()
