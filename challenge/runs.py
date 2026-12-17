"""Pinned control adapters, trace checks and cost accounting for the final study."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict

from atlas.archive import DEVICES, load_panel, store_panel
from atlas.checks import equivalent, receipt_check, validate_accounting
from atlas.core import OPS, ROOT, atomic, digest, read
from atlas.experiment import SOURCE, run_epoch
from atlas.ledger import ledger
from atlas.metrics import dominates, joint
from atlas.model import Model
from atlas.policy import Device, arms
from atlas.simulator import DESIGN, Scenario, load_tasks
from followup.allocation import Plan as PooledPlan
from followup.evaluate import allocate, check_run, first_charge
from followup.experiment import AGENTS, BILLING
from followup.experiment import LOCK as PREVIOUS
from followup.experiment import stats as previous_stats
from scripts.controls import score
from scripts.strategies import METHODS, activate

from .chooser import CAPS, Plan
from .development import FOLDER
from .evaluate import MODE
from .evaluate import run as budgeted
from .evaluate import verify as verify_budget
from .journal import LoggedModel

BASE = ROOT / "traces/challenge"
HERE = ROOT / "challenge"
RES = read(HERE / "reservation.json")
PROFILES = RES["endpoints"]
MODES = list(dict.fromkeys([MODE, "allocation", *AGENTS, *METHODS, *DESIGN["comparators"]]))
PAIRS = tuple((d, seed) for d, spec in PROFILES.items() for seed in spec["seeds"])


def chosen():
    return Plan(**read(FOLDER / "selected.json")["selected"])


def previous():
    return PooledPlan(**read(PREVIOUS)["study"]["plan"])


@contextmanager
def register():
    from .seal import check

    check()
    if set(DEVICES) & set(PROFILES):
        raise ValueError("preexisting target registration")
    try:
        for key, r in PROFILES.items():
            DEVICES[key] = Device(key, r["vendor"], r["bandwidth"], r["fp32"], r["wave"])
        yield
    finally:
        for key in PROFILES:
            DEVICES.pop(key, None)


def scenario(device, seed):
    if (device, seed) not in PAIRS or device not in DEVICES:
        raise ValueError("unregistered pair")
    return Scenario(device, seed, load_panel(SOURCE)["calibration"])


def external(sc, mode, engine):
    """Upstream strategy order with no access to scores or unused labels."""
    groups = []
    for n, op in enumerate(OPS):
        tasks = [t for t in load_tasks("test") if t.op == op]
        purchases = {t.id: [] for t in tasks}

        def callback(task, code):
            row = purchases[task.id]
            if task not in tasks or code in row or len(row) >= CAPS[-1]:
                raise ValueError("invalid request")
            a = next(a for a in arms(task) if a.code == code)
            row.append(code)
            return sc.observe(task, a)[1].get("gain", 0.0)

        order = METHODS[mode](tasks, callback, engine, sc.name, sc.seed + 100 * n)
        equivalent(purchases, order["orders"])
        groups.append(score(sc, tasks, mode, order))
    return dict(
        kind="simulation",
        device=sc.name,
        seed=sc.seed,
        policy=mode,
        probes=[],
        source_s=0.0,
        families=groups,
    )


def execute(device, seed, mode, model, work, *, resume):
    sc = scenario(device, seed)
    if mode == MODE:
        return budgeted(sc, chosen())
    if mode == "allocation":
        return allocate(sc, previous())
    if mode in METHODS:
        return external(sc, mode, model)
    return run_epoch(device, mode, model, work, seed=seed, resume=resume)


def stats(run, cap):
    record = previous_stats(run, cap)
    if run["policy"] == MODE:
        first = first_charge(run, cap)
        record.update(marginal_first_seconds=first["marginal"], cold_first_seconds=first["cold"])
    return record


def checked(run, device, seed, mode, receipts):
    if (run["seed"], run["device"], run["policy"], run["kind"]) != (
        seed,
        device,
        mode,
        "simulation",
    ):
        raise ValueError("episode identity mismatch")
    if mode == MODE:
        equivalent(run["plan"], asdict(chosen()))
        verify_budget(run)
    elif mode == "allocation":
        equivalent(run["plan"], asdict(previous()))
        check_run(run)
    bill = dict(run, policy=BILLING.get(mode, mode))
    keys = receipt_check(bill, receipts)
    validate_accounting(bill)
    ledger(bill, receipts)
    for cap in CAPS:
        stats(run, cap)
    return keys


def read_episode(path, lock):
    record = load_panel(path)
    if record["lock"] != lock or record["digest"] != digest(record["run"]):
        raise ValueError("trace changed")
    return record["run"]


def search(args):
    from .seal import check

    seal = check()["root"]
    activate(args.modules)
    model = LoggedModel(args.meter, args.llama, args.gguf, args.traces / "inference.json", seal)
    for device, seed in PAIRS:
        for mode in MODES:
            model.context = (device, seed, mode)
            path = args.traces / device / str(seed) / f"{mode}.json.gz"
            if path.exists():
                result = read_episode(path, seal)
            else:
                result = execute(device, seed, mode, model, args.work / seal, resume=True)
            ids = checked(result, device, seed, mode, model.folder)
            for key in ids:
                p = args.traces / "receipts" / (key + ".json")
                data = (model.folder / p.name).read_bytes()
                if p.is_file() and p.read_bytes() != data:
                    raise ValueError("conflicting inference receipt")
                if not p.exists():
                    atomic(p, data)
            if not path.exists():
                store_panel(path, dict(lock=seal, run=result, digest=digest(result)))
            end = stats(result, 16)
            print(
                device,
                seed,
                mode,
                "saved",
                end["attempts"],
                "trials",
                end["model_calls"],
                "calls",
                flush=True,
            )


def decisions(points):
    selected = next(p for p in points if p["policy"] == MODE and p["checkpoint"] == 16)
    cold = dict(selected, gpu_seconds=selected["gpu_seconds"] + selected["source_seconds"])
    return [
        dict(
            policy=p["policy"],
            checkpoint=p["checkpoint"],
            warm=joint(selected, p),
            cold=joint(cold, dict(p, gpu_seconds=p["gpu_seconds"] + p["source_seconds"])),
            pareto=not any(dominates(q, p) for q in points),
        )
        for p in points
    ]


def strict(saved, replayed):
    equivalent(saved, replayed)
    if decisions(saved) != decisions(replayed):
        raise ValueError("strict comparisons changed at a numerical boundary")


def reconstruct(args):
    from .seal import check

    seal = check()["root"]
    activate(args.modules)
    model = Model(args.traces / "receipts")
    required = set()
    for device, seed in PAIRS:
        folder = args.traces / device / str(seed)
        if set(MODES) != {p.name[:-8] for p in folder.glob("*.json.gz")}:
            raise ValueError("missing or unexpected policy")
        group = {}
        stored, regenerated = [], []
        for mode in MODES:
            run = read_episode(folder / f"{mode}.json.gz", seal)
            required.update(checked(run, device, seed, mode, model.folder))
            clone = execute(device, seed, mode, model, args.work / "replay", resume=False)
            equivalent(run, clone)
            stored.extend(stats(run, c) for c in CAPS)
            regenerated.extend(stats(clone, c) for c in CAPS)
            group[mode] = clone
        strict(stored, regenerated)
        print("replayed", device, seed, len(group), flush=True)
        yield group
    if {p.stem for p in model.folder.glob("*.json")} != required:
        raise ValueError("incomplete receipt binding")
