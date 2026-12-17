"""Execute the prospectively reserved follow-up without changing the primary inputs."""

from __future__ import annotations

import argparse
import math
from contextlib import contextmanager
from pathlib import Path

from atlas.analysis import application, bounds, forecast_scenario
from atlas.archive import DEVICES, load_panel, store_panel
from atlas.checks import equivalent, receipt_check, validate_accounting
from atlas.core import OPS, ROOT, atomic, digest, file_hash, geomean, read, save
from atlas.experiment import SOURCE, flatten, point, run_epoch
from atlas.freeze import verify
from atlas.ledger import ledger
from atlas.metrics import dominates, joint
from atlas.model import Model
from atlas.policy import Device, arms
from atlas.search import CAPS
from atlas.simulator import DESIGN, Scenario, load_tasks
from followup.allocation import Plan
from followup.audit import continuation, preceding_feedback, preparation
from followup.development import run as development
from followup.evaluate import allocate, check_run, first_charge
from followup.recheck import validate as validate_offers
from scripts.controls import binding as supplement_binding
from scripts.controls import score
from scripts.report import table
from scripts.strategies import METHODS, activate

BASE = ROOT / "followup"
LOCK = BASE / "freeze.json"
RESERVATION = read(BASE / "reservation.json")
PROFILE = RESERVATION["holdout"]
DEVICE = PROFILE["profile"]
SEEDS = RESERVATION["seeds"]
SELECTION = ROOT / "traces/selection"
PROPOSAL = "allocation"
MODES = [PROPOSAL, "atlas", "evolution", "portfolio", "minimal", *METHODS]
MODES += [p for p in DESIGN["comparators"] if p not in MODES]
AGENTS = ("minimal", "evolution", "portfolio", "oe_database")
BILLING = {"oe_database": "evolution", "kt_mls": "autotune"}
OPERATING = 8


def lock_data():
    primary = verify()
    supplemental = supplement_binding()
    equivalent(supplemental, read(ROOT / "supplements/lock.json"))
    if RESERVATION["original"] != primary["root"]:
        raise ValueError("different reference protocol")
    sources = [
        *BASE.glob("*.py"),
        BASE / "design.md",
        BASE / "reservation.json",
        ROOT / "scripts/report.py",
        *SELECTION.glob("*.json*"),
    ]
    files = {str(p.relative_to(ROOT)): file_hash(p) for p in sources}
    return dict(
        files=files,
        original=primary["root"],
        strategies=digest(supplemental),
        primary=[PROPOSAL, OPERATING],
        comparisons={m: 16 for m in AGENTS},
        plan=read(SELECTION / "selection.json")["selected"],
        seeds=SEEDS,
        policies=MODES,
    )


def freeze():
    if LOCK.exists():
        raise ValueError("already locked")
    if len(list(SELECTION.glob("*.json.gz"))) != 18:
        raise ValueError("incomplete development grid")
    equivalent(development(SELECTION, full=True), read(SELECTION / "selection.json"))
    print("Repriced development", preparation(SELECTION)["development_s"], flush=True)
    data = lock_data()
    save(LOCK, dict(study=data, root=digest(data)))


def check():
    current = lock_data()
    lock = read(LOCK)
    equivalent(lock, dict(study=current, root=digest(current)))
    return lock


@contextmanager
def registered():
    """Register the new descriptor in this process only, after verifying all inputs."""
    check()
    if DEVICE in DEVICES:
        raise ValueError("target already registered")
    DEVICES[DEVICE] = Device(
        DEVICE, PROFILE["vendor"], PROFILE["bandwidth"], PROFILE["fp32"], PROFILE["wave"]
    )
    try:
        yield
    finally:
        del DEVICES[DEVICE]


def scenario(seed):
    if seed not in SEEDS or DEVICE not in DEVICES:
        raise ValueError("unregistered scenario")
    return Scenario(DEVICE, seed, load_panel(SOURCE)["calibration"])


def external_run(seed, mode, engine):
    sc = scenario(seed)
    families = []
    for ix, op in enumerate(OPS):
        tasks = [t for t in load_tasks("test") if t.op == op]
        paid = {t.id: [] for t in tasks}

        def observe(t, code):
            line = paid[t.id]
            if t not in tasks or code in line or len(line) >= 16:
                raise ValueError("unknown or repeated discovery")
            arm = next(a for a in arms(t) if a.code == code)
            line.append(code)
            return sc.observe(t, arm)[1].get("gain", 0.0)

        order = METHODS[mode](tasks, observe, engine, DEVICE, seed + ix * 100)
        equivalent(paid, order["orders"])
        families.append(score(sc, tasks, mode, order))
    return dict(
        policy=mode,
        device=DEVICE,
        seed=seed,
        source_s=0.0,
        probes=[],
        families=families,
        kind="simulation",
    )


def execute(seed, mode, engine, work, *, resume):
    if mode == PROPOSAL:
        return allocate(scenario(seed), Plan(**read(LOCK)["study"]["plan"]))
    if mode in METHODS:
        return external_run(seed, mode, engine)
    return run_epoch(DEVICE, mode, engine, work, seed=seed, resume=resume)


def checked(run, seed, mode, receipts):
    if (run["device"], run["seed"], run["policy"], run["kind"]) != (
        DEVICE,
        seed,
        mode,
        "simulation",
    ):
        raise ValueError("different run identity")
    if mode == PROPOSAL:
        check_run(run)
        equivalent(run["plan"], read(LOCK)["study"]["plan"])
    bill = dict(run, policy=BILLING.get(mode, mode))
    ids = receipt_check(bill, receipts)
    validate_accounting(bill)
    ledger(bill, receipts)
    return ids


def stats(run, cap):
    mode = run["policy"]
    # Reuse the exact prompt/meter schema and trial repricing of the frozen controls.
    summary = point(dict(run, policy=BILLING.get(mode, mode)), cap)
    summary["policy"] = mode
    summary["first_task_attributed_s"] = summary["marginal_first_seconds"]
    overhead = preceding_feedback(run, cap)
    summary["marginal_first_seconds"] += overhead
    summary["cold_first_seconds"] += overhead
    if mode == PROPOSAL:
        first = first_charge(run, cap)
        summary.update(marginal_first_seconds=first["marginal"], cold_first_seconds=first["cold"])
    return summary


def search(args):
    lock = check()
    activate(args.modules)
    model = Model(args.meter, args.llama, args.gguf)
    out = args.traces
    for seed in SEEDS:
        for mode in MODES:
            path = out / str(seed) / f"{mode}.json.gz"
            if path.exists():
                item = load_panel(path)
                if item["lock"] != lock["root"] or digest(item["run"]) != item["digest"]:
                    raise ValueError("stale or corrupt checkpoint")
                run = item["run"]
            else:
                run = execute(seed, mode, model, args.work / lock["root"], resume=True)
            ids = checked(run, seed, mode, model.folder)
            for key in ids:
                name = key + ".json"
                atomic(out / "receipts" / name, (model.folder / name).read_bytes())
            if not path.exists():
                store_panel(path, dict(lock=lock["root"], run=run, digest=digest(run)))
            print(
                seed,
                mode,
                [
                    (cap, round(stats(run, cap)["speed"], 5), stats(run, cap)["accepted"])
                    for cap in CAPS
                ],
                flush=True,
            )


def read_runs(args):
    lock = check()
    modules = getattr(args, "modules", None)
    if not modules:
        raise ValueError("a full report requires the pinned upstream modules")
    activate(modules)
    model = Model(args.traces / "receipts")
    seen = set()
    all_runs = {}
    for seed in SEEDS:
        current = {}
        for mode in MODES:
            path = args.traces / str(seed) / f"{mode}.json.gz"
            item = load_panel(path)
            data = item["run"]
            if item["lock"] != lock["root"] or digest(data) != item["digest"]:
                raise ValueError("changed episode")
            seen.update(checked(data, seed, mode, model.folder))
            equivalent(data, execute(seed, mode, model, args.work, resume=False))
            current[mode] = data
        all_runs[seed] = current
        print("checked", seed, flush=True)
    if seen != {p.stem for p in model.folder.glob("*.json")}:
        raise ValueError("missing or excess model receipt")
    return all_runs


def comparisons(a, b):
    cold_a = dict(a, gpu_seconds=a["gpu_seconds"] + a["source_seconds"])
    cold_b = dict(b, gpu_seconds=b["gpu_seconds"] + b["source_seconds"])
    room = b["gpu_seconds"] / 2 - a["gpu_seconds"]
    return dict(
        speed_ratio=a["speed"] / b["speed"],
        coverage_gap=a["coverage"] - b["coverage"],
        gpu_ratio=a["gpu_seconds"] / b["gpu_seconds"],
        token_ratio=a["tokens"] / b["tokens"] if b["tokens"] else None,
        marginal=joint(a, b),
        cold=joint(cold_a, cold_b),
        min_reuses_for_half_gpu=max(
            1, math.ceil((a["source_seconds"] - 0.5 * b["source_seconds"]) / room)
        )
        if room > 0
        else None,
    )


def episode(seed, runs):
    points = [stats(run, cap) for run in runs.values() for cap in CAPS]
    for p in points:
        p["pareto"] = not any(dominates(q, p) for q in points)
    target = stats(runs[PROPOSAL], OPERATING)
    targets = {name: stats(runs[name], 16) for name in AGENTS}
    cmp = {name: comparisons(target, b) for name, b in targets.items()}
    for name in AGENTS:
        cmp[name]["paired"] = bounds(flatten(runs[PROPOSAL], OPERATING), flatten(runs[name], 16))
    first = next(iter(cmp.values()))
    all_agents = {
        kind: {key: all(v[kind][key] for v in cmp.values()) for key in first[kind]}
        for kind in ("marginal", "cold")
    }
    broader = {
        name: comparisons(target, stats(run, 16))
        for name, run in runs.items()
        if name != PROPOSAL and name not in AGENTS
    }
    sc = scenario(seed)
    forecast = forecast_scenario(sc, load_panel(SOURCE))["summary"]
    app = application(runs[PROPOSAL], sc, OPERATING)
    return dict(
        seed=seed,
        points=points,
        allocation=target,
        agents=targets,
        comparison=cmp,
        all_agents=all_agents,
        other_controls=broader,
        forecast=forecast,
        application=app,
    )


def report(args):
    groups = read_runs(args)
    runs = [r for values in groups.values() for r in values.values()]
    audits = {
        seed: continuation(values[PROPOSAL], scenario(seed)) for seed, values in groups.items()
    }
    for seed, audit in audits.items():
        store_panel(args.out / f"continuation-{seed}.json.gz", audit)
    counts = validate_offers(
        [*runs, *audits.values()],
        read(LOCK)["root"],
        args.traces / "rebuilds",
        args.work / "rebuild",
        args.llc,
    )
    episodes = [
        dict(episode(seed, values), diagnostics=audits[seed]["summary"])
        for seed, values in groups.items()
    ]
    result = dict(
        kind="independent follow-up simulation",
        lock=read(LOCK)["root"],
        profile=PROFILE,
        development_preparation=preparation(SELECTION),
        verified_decisions=True,
        rebuilds=counts,
        episodes=episodes,
        marginal_joint=sum(e["all_agents"]["marginal"]["pass"] for e in episodes),
        cold_joint=sum(e["all_agents"]["cold"]["pass"] for e in episodes),
        gm_speed=geomean(e["allocation"]["speed"] for e in episodes),
    )
    args.out.mkdir(exist_ok=True, parents=True)
    save(args.out / "study.json", result)
    table(
        args.out / "points.csv", [dict(seed=e["seed"], **r) for e in episodes for r in e["points"]]
    )
    table(
        args.out / "decisions.csv",
        [
            dict(seed=seed, **r)
            for seed, values in groups.items()
            for r in flatten(values[PROPOSAL], OPERATING)
        ],
    )
    print("All four agents", result["marginal_joint"], "of", len(SEEDS))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("freeze")
    sub.add_parser("check")
    for name in ("search", "report"):
        q = sub.add_parser(name)
        q.add_argument("--traces", type=Path, required=True)
        q.add_argument("--work", type=Path, required=True)
        q.add_argument("--modules", type=Path, required=True)
        if name == "search":
            q.add_argument("--meter", type=Path, required=True)
            q.add_argument("--llama")
            q.add_argument("--gguf")
        else:
            q.add_argument("--out", type=Path, required=True)
            q.add_argument("--llc", type=Path, help="Build missing checkpoints from scratch")
    args = p.parse_args()
    if args.cmd == "freeze":
        freeze()
    elif args.cmd == "check":
        print(check()["root"])
    else:
        with registered():
            (search if args.cmd == "search" else report)(args)


if __name__ == "__main__":
    main()
