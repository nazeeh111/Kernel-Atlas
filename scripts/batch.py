"""Ask the budgeted transfer policy for one measurement, or replay a purchased prefix.

This front end cannot execute model text or activate a kernel. It materializes
the allowlisted source needed by an independent measurement process.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from atlas.archive import DEVICES, load_panel
from atlas.checks import equivalent
from atlas.core import SCHEDULES, Task, atomic, digest, emit, read, save
from atlas.experiment import SOURCE
from atlas.metrics import numeric
from atlas.policy import Device, Label, Prior, arms
from atlas.simulator import load_tasks, source_labels
from challenge.chooser import MARGIN, Observation, Plan, paired_score, propose
from challenge.development import FOLDER
from challenge.evaluate import mean_build_s, verify
from challenge.seal import check
from scripts.import_panel import unique


def hardware(raw):
    d = Device(**raw)
    if (
        type(d.name) is not str
        or not d.name.strip()
        or type(d.vendor) is not str
        or not d.vendor.strip()
        or type(d.wave) is not int
        or d.wave not in (32, 64)
        or not all(numeric(x) and x > 0 for x in (d.bandwidth, d.fp32))
    ):
        raise ValueError("invalid device description")
    return d


def source_data(spec):
    if spec == "simulation":
        return source_labels(load_panel(SOURCE)), "simulated source archive"
    if not isinstance(spec, list):
        raise ValueError("use simulation or a list of source devices")
    result = {}
    for group in spec:
        if set(group) != {"device", "observations"} or not group["observations"]:
            raise ValueError("missing source observations")
        d = hardware(group["device"])
        if any(d.name == s.name for s in result):
            raise ValueError("duplicate device")
        result[d] = []
        for r in group["observations"]:
            if set(r) != {"task", "code", "ratio"}:
                raise ValueError("expected source task, code and speed ratio")
            t = Task(**r["task"])
            if r["code"] not in SCHEDULES:
                raise ValueError("unknown source specialization")
            a = next(a for a in arms(t) if a.code == r["code"])
            g = r["ratio"]
            if g is not None and (not numeric(g) or g <= 0):
                raise ValueError("invalid source ratio")
            result[d].append(Label(a, -2.0 if g is None else math.log(g)))
    return result, "caller measurements" if result else "empty archive"


def query(task, arm, seen, identity):
    name = f"{task.op}_{arm.code}.cu"
    target = SCHEDULES[arm.code]
    extent = target.block * target.width
    reused = any(
        t.op == task.op
        and t.id != task.id
        and r.code == arm.code
        and y.log_ratio is not None
        and y.log_ratio >= MARGIN
        for t, r, y in seen
    )
    kind = "retune" if any(t.id == task.id for t, a, o in seen) else "reuse" if reused else "probe"
    sha = sha256(emit(task.op, arm.code).encode()).hexdigest()
    return dict(
        ticket=digest([identity, len(seen), task.id, sha]),
        task=task.record(),
        code=arm.code,
        action=kind,
        sha256=sha,
        filename=name,
        entry="atlas_generated",
        block_x=target.block,
        grid_x=(task.rows * task.cols + extent - 1) // extent,
    )


def measurement(item, request, arm):
    expect = {"ticket", "duration_s", "failed"}
    if item.get("failed") is False:
        expect.add("timing_us")
    if (
        set(item) != expect
        or type(item["failed"]) is not bool
        or item["ticket"] != request["ticket"]
    ):
        raise ValueError("wrong purchase, timing or request identity")
    key = arm.id
    score = None if item["failed"] else paired_score(item["timing_us"])
    result = Observation(key, item["duration_s"], score)
    if score is not None and result.duration_s < 1e-6 * math.fsum(
        math.fsum(s) for s in item["timing_us"].values()
    ):
        raise ValueError("charged duration omits timing work")
    return result


class Requested(Exception):
    pass


def step(document):
    lock = check()["root"]
    fixed = {"device", "tasks", "setup_s", "mean_build_s", "allowance_s", "sources", "history"}
    if set(document) != fixed or not isinstance(document["history"], list):
        raise ValueError("incomplete or unknown request fields")
    history = document["history"]
    tasks = [Task(**t) for t in document["tasks"]]
    device = hardware(document["device"])
    sources, description = source_data(document["sources"])
    prior = Prior(sources, device)
    selected = read(FOLDER / "selected.json")["selected"]
    plan = Plan(document["allowance_s"], selected["rank_weight"])
    identity = digest([lock, {k: v for k, v in document.items() if k != "history"}])
    seen = []
    pending = None

    def buy(t, a):
        nonlocal pending, identity
        request = query(t, a, seen, identity)
        if len(seen) == len(history):
            pending = request
            raise Requested
        r = history[len(seen)]
        observed = measurement(r, request, a)
        seen.append((t, a, observed))
        identity = digest([identity, r])
        return observed

    try:
        trace = propose(
            tasks,
            prior,
            plan,
            buy,
            setup_s=document["setup_s"],
            mean_build_s=document["mean_build_s"],
        )
    except Requested:
        trace = None
    if len(seen) != len(history):
        raise ValueError("unexpected observation beyond stopping")
    return dict(
        gpu_action="keep",
        tokens=0,
        policy=lock,
        source=description,
        phase="measure" if pending else "discovery complete",
        next=pending,
        paid=len(seen),
        failures=sum(o.log_ratio is None for t, a, o in seen),
        known_s=document["setup_s"] + math.fsum(o.duration_s for t, a, o in seen),
        trace=trace,
    )


def demo(prefix=None):
    """Reconstruct a development stream without accessing any target trace."""
    binding = check()["root"]
    selected = read(FOLDER / "selected.json")["selected"]
    name = f"46117-{int(selected['target_s'])}-{round(selected['rank_weight'] * 100)}.json.gz"
    run = load_panel(FOLDER / name)["run"]
    verify(run)
    equivalent(run["plan"], selected)
    tasks = load_tasks("test")
    by_id = {t.id: t for t in tasks}
    events = sorted(
        (e for f in run["families"] for r in f["tasks"] for e in r["history"]),
        key=lambda e: e["sequence"],
    )
    if prefix is None:
        prefix = len(events)
    if not 0 <= prefix <= len(events):
        raise ValueError("prefix outside recorded development stream")
    document = dict(
        device=asdict(DEVICES[run["device"]]),
        tasks=[asdict(t) for t in tasks],
        setup_s=math.fsum(c for f in run["families"] for c in f["preparation"].values()),
        mean_build_s=mean_build_s(),
        allowance_s=selected["target_s"],
        sources="simulation",
    )
    identity = digest([binding, document])
    rows = []
    seen = []
    for trial in events[:prefix]:
        t = by_id[trial["task"]]
        a = next(a for a in arms(t) if a.code == trial["code"])
        request = query(t, a, seen, identity)
        equivalent(request["action"], trial["action"])
        row = dict(
            ticket=request["ticket"], duration_s=trial["gpu_seconds"], failed=trial["failed"]
        )
        if not row["failed"]:
            row.update(timing_us=trial["timing_us"])
        seen.append((t, a, measurement(row, request, a)))
        rows.append(row)
        identity = digest([identity, row])
    document.update(history=rows)
    result = step(document)
    if prefix < len(events):
        expected = events[prefix]
        for key in ("action", "code"):
            equivalent(expected[key], result["next"][key])
        equivalent(expected["task"], result["next"]["task"]["id"])
    else:
        equivalent(run["allocation"], result["trace"])
    return document, result


def output(folder, result):
    folder.mkdir(parents=True, exist_ok=True)
    if result["next"]:
        p = result["next"]
        name = p["filename"]
        body = emit(p["task"]["op"], p["code"])
        if (
            name != f"{p['task']['op']}_{p['code']}.cu"
            or sha256(body.encode()).hexdigest() != p["sha256"]
        ):
            raise ValueError("invalid program")
        path = folder / name
        if path.exists() and path.read_text() != body:
            raise ValueError("refusing to overwrite a different program")
        atomic(path, body)
    save(folder / "decision.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    api = p.add_mutually_exclusive_group(required=True)
    api.add_argument("--request", type=Path)
    api.add_argument("--demo", action="store_true")
    p.add_argument("--prefix", type=int, help="number of purchased demo trials, default all")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.demo:
        q, result = demo(args.prefix)
        save(args.out / "example-request.json", q)
    else:
        if args.prefix is not None:
            p.error("--prefix is for the demonstration only")
        q = json.loads(args.request.read_text(), object_pairs_hook=unique)
        result = step(q)
    output(args.out, result)
    print(json.dumps({k: v for k, v in result.items() if k != "trace"}, indent=2))
