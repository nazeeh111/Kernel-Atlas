"""Close the forecasts from the saved discovery prefixes without calling the simulator."""

from __future__ import annotations

import argparse
import math
from collections import defaultdict

from atlas.archive import DEVICES, load_panel
from atlas.core import OPS, ROOT, SCHEDULES, digest, read, save
from atlas.experiment import SOURCE
from atlas.policy import Label, Posterior, Prior, arms, covariance
from atlas.simulator import load_tasks, source_labels
from challenge.chooser import paired_score
from challenge.runs import register
from followup.experiment import registered
from scripts import recount
from stability.inputs import pack, unpack

from . import evidence
from . import frame as f

DATA = ROOT / "traces/sibling-prediction"
TASKS = sorted(load_tasks("test"), key=lambda x: -x.rows * x.cols)
METHODS = ("source", "specs", "pilot", "online")


def inputs(root):
    files = {
        f.HERE / p for p in ("predict.py", "prediction.md", "prediction_eval.py", "comparison.py")
    }
    files |= {f.locate(*d, f.CANDIDATE)[1] for d in f.DRAWS}
    return dict(
        method=f.file_set(files),
        search=root,
        scenarios=len(f.DRAWS),
        codes=list(SCHEDULES),
        ordered_tasks=[t.id for t in TASKS],
        estimators=list(METHODS),
        seed=f.SEED,
        repetitions=f.REPS,
    )


def label(event):
    """Expose a measured ratio only after forecasts for that task are complete."""
    if event["failed"]:
        return None
    ratio = paired_score(event["timing_us"])
    if ratio != event["estimate"]:
        raise ValueError("different paired discovery ratio")
    return ratio


def forecast(task, prior, weighted, past):
    if not past or len(past) > 3 or any(t.id == task.id or t.op != task.op for t, _, _ in past):
        raise ValueError("only earlier, distinct sibling tasks are permitted")
    if len({t.id for t, _, _ in past}) != len(past):
        raise ValueError("repeated sibling")
    valid = [Label(a, z) for t, a, z in past if z is not None]
    if any(t.id != a.task for t, a, z in past):
        raise ValueError("measurement belongs to a different task")
    pilot = valid[:1] if past[0][2] is not None else []
    one = Posterior(weighted, pilot)
    live = Posterior(weighted, valid)
    records = []
    for candidate in arms(task):
        pred = one.predict(candidate)[0]
        base = weighted(candidate)[0]
        # Closed form of the one-observation update. A failed first pilot gives no adjustment.
        check = base
        if pilot:
            a = pilot[0].arm
            residual = max(-1.0, min(1.0, pilot[0].log_gain - weighted(a)[0]))
            check += covariance(candidate, a) * residual / (covariance(a, a) + 0.04**2)
        recount.close(check, pred, "pilot posterior mismatch")
        records.append(
            dict(
                code=candidate.code,
                source=prior(candidate)[0],
                specs=base,
                pilot=pred,
                online=live.predict(candidate)[0],
            )
        )
    return records


def predict(device, sources, observations):
    """The caller iterator yields one measurement per task in the frozen order."""
    equal = Prior(sources, device, "source")
    weighted = Prior(sources, device, "specs")
    prior = defaultdict(list)
    rows = []
    purchases = []
    for t in TASKS:
        past = prior[t.op]
        if past:
            guesses = forecast(t, equal, weighted, past)
            rows.append(
                dict(
                    task=t.id,
                    op=t.op,
                    category=t.category,
                    split=t.split,
                    earlier=[(u.id, a.code, z) for u, a, z in past],
                    forecasts=guesses,
                )
            )
        event = next(observations)
        if event["task"] != t.id or event["sequence"] != len(purchases):
            raise ValueError("future or out-of-order target observation")
        a = next(q for q in arms(t) if q.code == event["code"])
        if past:
            v = next(x for x in guesses if x["code"] == a.code)
            if v["online"] != event["mu"]:
                raise ValueError("forecast differs from the recorded acquisition mean")
        z = label(event)
        purchases.append(
            dict(
                task=t.id,
                code=a.code,
                first=not past,
                failed=event["failed"],
                sequence=len(purchases),
                discovery_s=event["gpu_seconds"],
                preparation_s=event["setup_s"],
                log_ratio=z,
            )
        )
        past.append((t, a, z))
    if next(observations, None) is not None or len(rows) != 18 or len(prior) != len(OPS):
        raise ValueError("incomplete sibling comparison")
    return dict(forecasts=rows, purchases=purchases)


def observations(run):
    """Retrieve only the first purchase of each task. Never expose a gate or score."""
    path = run["allocation"]["path"]
    tasks = {t["task"]: t for b in run["families"] for t in b["tasks"]}
    prep = {name: z for b in run["families"] for name, z in b["preparation"].items()}
    for i, t in enumerate(TASKS):
        x = tasks[t.id]["history"][0]
        pick = path[i]
        if (
            x["code"] != pick["code"]
            or pick["task"] != t.id
            or x["round"] != 4
            or x["sequence"] != i
            or x["action"] not in ("probe", "reuse")
            or pick["estimate"] != x["estimate"]
        ):
            raise ValueError("incorrect initial prefix")
        recount.discovery(x, run["device"], run["seed"], "search")
        setup = math.fsum(
            recount.compile_price(run["device"], run["seed"], t.id, k, "setup")
            for k in recount.REFS
        )
        recount.close(prep[t.id], setup, "unpaid references")
        yield dict(x, mu=pick["mu"], setup_s=setup)


def group(root):
    sources = source_labels(load_panel(SOURCE))
    with registered(), register():
        for p, s in f.DRAWS:
            run = evidence.episode((p, s, f.CANDIDATE), root)
            values = predict(DEVICES[run["device"]], sources, observations(run))
            yield dict(profile=p, seed=s, **values)


def write(*, resume=False):
    root = f.check()
    data = inputs(root)
    version = digest(data)
    if (DATA / "complete.json").exists():
        raise ValueError("already completed")
    DATA.mkdir(exist_ok=resume, parents=True)
    header = DATA / "inputs.json"
    if resume:
        if read(header) != data:
            raise ValueError("changed inputs")
    else:
        save(header, data)
    signatures = []
    for i, result in enumerate(group(root)):
        path = DATA / f"draw-{i:02d}.json.gz"
        key = digest([version, result])
        if path.exists():
            if digest([version, unpack(path)]) != key:
                raise ValueError("changed forecast")
        else:
            pack(path, result)
        signatures.append(key)
        print(
            "Closed",
            result["profile"],
            result["seed"],
            len(result["forecasts"]),
            "tasks",
            flush=True,
        )
    save(DATA / "complete.json", dict(root=version, draws=signatures))


def read_all(root, *, replay=False):
    version = inputs(root)
    index = read(DATA / "complete.json")
    check = digest(version)
    if (
        read(DATA / "inputs.json") != version
        or index["root"] != check
        or len(index["draws"]) != 23
        or {p.name for p in DATA.glob("*.json.gz")} != {f"draw-{i:02d}.json.gz" for i in range(23)}
    ):
        raise ValueError("partial or altered prediction panel")
    results = []
    for i, (p, s) in enumerate(f.DRAWS):
        value = unpack(DATA / f"draw-{i:02d}.json.gz")
        if digest([check, value]) != index["draws"][i] or (value["profile"], value["seed"]) != (
            p,
            s,
        ):
            raise ValueError("changed prediction")
        results.append(value)
    if replay:
        for got, wanted in zip(group(root), results, strict=True):
            if digest(got) != digest(wanted):
                raise ValueError("unable to reproduce prediction")
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--close",
        action="store_true",
        help="record only the already published discovery prefixes, once",
    )
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if args.close:
        write(resume=args.resume)
    elif not args.resume:
        print(len(read_all(f.check(), replay=True)), "draws regenerated")
    else:
        p.error("use --resume only with --close")
