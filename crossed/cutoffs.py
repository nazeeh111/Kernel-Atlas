"""Check each budget interruption against immutable untruncated simulation histories."""

from __future__ import annotations

import argparse
import math
import statistics as st
import tempfile
import time
from collections import Counter
from fractions import Fraction
from pathlib import Path

from atlas.core import ROOT, digest, file_hash, geomean, read, save
from atlas.experiment import flatten
from atlas.metrics import suite
from challenge import runs
from followup.experiment import registered
from scripts import recount
from scripts.report import table
from stability import inputs

from . import deadline, evidence, reconfirm, spending
from . import frame as f
from .comparison import price_name
from .criteria import HORIZONS

TRACES = ROOT / "traces/deadlines"
RESULTS = ROOT / "results/deadlines"
NANO = 1_000_000_000
REPORT = ("task", "offered", "accepted", "winner", "speed")
TRIAL = ("task", "code", "kind", "compile_s", "gpu_seconds", "failed", "timing_us", "gain")


def preceding(run):
    """Derive the operation order from per-task records, without using the budgeted runner."""
    tasks = {task["task"]: task for family in run["families"] for task in family["tasks"]}
    if tuple(tasks) != inputs.TASKS or run["policy"] != f.CANDIDATE:
        raise ValueError("wrong order or policy")
    for name in inputs.TASKS:
        for ref in ("vendor", "compiled"):
            seconds = recount.compile_price(run["device"], run["seed"], name, ref, "setup")
            yield "setup", 0, name, ref, dict(gpu_seconds=seconds)
    history = sorted(
        (row for t in tasks.values() for row in t["history"]), key=lambda r: r["sequence"]
    )
    if [r["sequence"] for r in history] != list(range(len(history))):
        raise ValueError("missing or duplicate purchases")
    for cap in f.CAPS:
        for t in history:
            if t["round"] == cap:
                yield "search", cap, t["task"], t["code"], {k: t[k] for k in TRIAL if k in t}
        for name, obj in tasks.items():
            for check in obj["confirmations"]:
                if check["checkpoint"] == cap:
                    yield (
                        "confirmation",
                        cap,
                        name,
                        check["code"],
                        {k: v for k, v in check.items() if k != "checkpoint"},
                    )
        yield "commit", cap, None, None, None


def billed(seconds, uses=1):
    return math.ceil(Fraction(seconds) * NANO / uses)


def reference(run, limit):
    """Recover the exact prefix that is visible at a given integer time."""
    ceiling = limit.worker_ns
    archive = billed(run["source_s"], limit.archive_uses) if limit.archive_uses else 0
    blocked = archive > ceiling
    upfront = 0 if blocked else archive
    data = []
    stages = []
    n = upfront
    partial = Counter()
    stop = None
    if blocked:
        stop = dict(
            phase="archive", checkpoint=0, task=None, code=None, reason="archive unavailable"
        )
    else:
        for step, cap, name, code, raw in preceding(run):
            if step == "commit":
                rows = [{k: r[k] for k in REPORT} for r in flatten(run, cap)]
                parent = run["allocation"]
                bundle = dict(
                    path=[r for r in parent["path"] if r["checkpoint"] <= cap],
                    checkpoints=[r for r in parent["checkpoints"] if r["checkpoint"] <= cap],
                    deployment=parent["deployment"],
                )
                stages.append(
                    dict(
                        checkpoint=cap,
                        events=len(data),
                        paid_ns=n,
                        decisions=rows,
                        discovery=bundle,
                        **suite(rows, 24),
                    )
                )
                continue
            required = billed(raw["gpu_seconds"])
            key = dict(phase=step, checkpoint=cap, task=name, code=code)
            available = {0: 32, 4: 32, 8: 64, 16: 128}[cap] * NANO - partial[name]
            expires = min(ceiling, n + available)
            if n + required > expires:
                reason = "exhausted" if n == expires else "interrupted"
                stop = dict(key, reason=("task limit " if expires < ceiling else "") + reason)
                if n < expires:
                    data.append(dict(key, outcome="cancelled", paid_ns=expires - n))
                n = expires
                break
            n += required
            partial[name] += required
            data.append(
                dict(
                    key, paid_ns=required, raw=raw, outcome="failed" if raw.get("failed") else "ok"
                )
            )
    chosen = (
        stages[-1]
        if stages
        else dict(
            checkpoint=0,
            paid_ns=0,
            decisions=[
                dict(task=t, offered=None, accepted=False, winner="incumbent", speed=1.0)
                for t in inputs.TASKS
            ],
        )
    )
    failed = [e["paid_ns"] for e in data if e["outcome"] == "failed"]
    receipt = dict(
        scope="serial simulation with instantaneous cancellation",
        gpu_action="keep",
        device=run["device"],
        seed=run["seed"],
        policy=f.CANDIDATE,
        plan=run["plan"],
        tokens=0,
        limit=dict(worker_ns=ceiling, archive_uses=limit.archive_uses),
        paid_ns=n,
        remaining_ns=ceiling - n,
        paid_archive_ns=upfront,
        required_archive_ns=archive,
        returned_cap=chosen["checkpoint"],
        committed_ns=chosen["paid_ns"],
        after_checkpoint_ns=n - chosen["paid_ns"],
        failures=len(failed),
        failed_ns=sum(failed),
        cancelled_ns=sum(e["paid_ns"] for e in data if e["outcome"] == "cancelled"),
        stopped=stop,
        **suite(chosen["decisions"], 24),
    )
    return dict(events=data, checkpoints=stages, decisions=chosen["decisions"], receipt=receipt)


def match(trial, run, limit):
    expected = reference(run, limit)
    for k in ("events", "checkpoints", "decisions", "receipt"):
        if digest(expected[k]) != digest(trial[k]):
            raise ValueError("different budget prefix " + k)
    if set(trial) != set(expected):
        raise ValueError("unexpected budget result")
    return expected["receipt"]


def controls(root, champion):
    for p, s in f.DRAWS:
        v = evidence.episode((p, s, champion), root)
        x = runs.stats(dict(v, kind="simulation"), 16)
        if not x["tokens"] or x["source_seconds"]:
            raise ValueError("unexpected resource terms for fixed comparator")
        yield p, s, {k: x[k] for k in ("gpu_seconds", "tokens", "accepted", "speed")}


def conditions(points):
    for p, s, ref in points:
        half = math.floor(Fraction(ref["gpu_seconds"]) * NANO / 2)
        yield p, s, ref, "same_allowance", deadline.Limit(283 * NANO)
        for uses in HORIZONS:
            yield p, s, ref, "half_of_fixed_agent", deadline.Limit(half, uses)


def matched_rows():
    out = {}
    for row in inputs.table(spending.OUT / "points.csv"):
        if row["policy"] == f.CANDIDATE:
            key = (row["profile"], int(row["seed"]), row["rule"])
            if key in out:
                raise ValueError("duplicate budget point")
            out[key] = row
    if len(out) != 2 * len(f.DRAWS):
        raise ValueError("missing comparison")
    return out


def compare(p, s, control, baseline, rule, trial, matched):
    x = trial["receipt"]
    ns = x["paid_ns"]
    limit = x["limit"]["worker_ns"]
    uses = x["limit"]["archive_uses"]
    speed = x["speed"] >= baseline["speed"]
    cover = x["accepted"] >= baseline["accepted"]
    half = 2 * ns <= Fraction(baseline["gpu_seconds"]) * NANO
    tokens = 2 * x["tokens"] <= baseline["tokens"]
    if (
        ns > limit
        or (rule == "half_of_fixed_agent" and not (half and tokens))
        or x["tokens"]
        or x["gpu_action"] != "keep"
    ):
        raise ValueError("simulation overspend or deployment")
    discrepancy = None
    if uses is None:
        other = matched[p, s, rule]
        if (
            other["control"] != control
            or float(other["reference_worker_s"]) != baseline["gpu_seconds"]
        ):
            raise ValueError("unmatched comparator")
        discrepancy = (
            int(other["checkpoint"]) != x["returned_cap"]
            or float(other["attainable_speed"]) != x["speed"]
            or int(other["attainable_admissions"]) != x["accepted"]
        )
    stop = x["stopped"] or {}
    return dict(
        profile=p,
        seed=s,
        rule=rule,
        archive=price_name(uses),
        fixed=control,
        reference_speed=baseline["speed"],
        reference_admissions=baseline["accepted"],
        reference_worker_s=baseline["gpu_seconds"],
        reference_tokens=baseline["tokens"],
        returned_cap=x["returned_cap"],
        limit_ns=limit,
        required_archive_ns=x["required_archive_ns"],
        paid_archive_ns=x["paid_archive_ns"],
        paid_ns=ns,
        committed_ns=x["committed_ns"],
        after_checkpoint_ns=x["after_checkpoint_ns"],
        tokens=x["tokens"],
        failed_ns=x["failed_ns"],
        cancelled_ns=x["cancelled_ns"],
        failures=x["failures"],
        operations=len(trial["events"]),
        stop=stop.get("reason", "complete"),
        phase=stop.get("phase", "complete"),
        speed=x["speed"],
        accepted=x["accepted"],
        speed_met=speed,
        admissions_met=cover,
        half_time=half,
        half_tokens=tokens,
        joint=bool(speed and cover and half and tokens),
        prefix_discrepancy=discrepancy,
    )


def assess(rows):
    if [(x["profile"], x["seed"]) for x in rows] != list(f.DRAWS):
        raise ValueError("incomplete budget distribution")
    return dict(
        n=len(rows),
        speed=geomean(x["speed"] for x in rows),
        returned=dict(Counter(str(x["returned_cap"]) for x in rows)),
        stops=dict(Counter(x["stop"] for x in rows)),
        where=dict(Counter(x["phase"] for x in rows)),
        prefix_differences=sum(x["prefix_discrepancy"] is True for x in rows),
        mean_worker_s=st.fmean(x["paid_ns"] for x in rows) / NANO,
        mean_beyond_checkpoint_s=st.fmean(x["after_checkpoint_ns"] for x in rows) / NANO,
        **{
            k: sum(x[k] for x in rows)
            for k in (
                "accepted",
                "paid_ns",
                "after_checkpoint_ns",
                "cancelled_ns",
                "failed_ns",
                "failures",
                "tokens",
                "operations",
                "speed_met",
                "admissions_met",
                "half_time",
                "half_tokens",
                "joint",
            )
        },
    )


def prepare():
    root = f.check()
    fixed = reconfirm.verify_selection(f.OUT)
    spending.verify()
    files = {
        Path(__file__),
        Path(deadline.__file__),
        f.HERE / "deadline.md",
        f.OUT / "summary.json",
        f.OUT / "points.csv",
        spending.OUT / "points.csv",
    }
    files.update(f.locate(p, s, m)[1] for p, s in f.DRAWS for m in (f.CANDIDATE, fixed))
    bound = dict(comparison=root, baseline=fixed, inputs=f.file_set(files))
    return bound, digest(bound)


def job(index, p, s, rule, limit):
    return dict(
        index=index,
        profile=p,
        seed=s,
        rule=rule,
        worker_ns=limit.worker_ns,
        uses=limit.archive_uses,
    )


def verify_one(path, checkpoint, lock, identity, original, limit):
    obj = inputs.unpack(path)
    if (
        obj["lock"] != lock
        or obj["job"] != identity
        or checkpoint["job"] != identity
        or obj["digest"] != digest(obj["run"])
        or not 0 < obj["cpu_wall_s"] < math.inf
    ):
        raise ValueError("unbound budget run")
    if checkpoint["state"] != "started" and (
        checkpoint["hash"] != file_hash(path)
        or checkpoint["state"] not in ("complete", "recovered")
        or not obj["cpu_wall_s"] <= checkpoint["wall_s"] < math.inf
    ):
        raise ValueError("changed budget run")
    match(obj["run"], original, limit)
    return obj


def generate(folder, resume):
    import fcntl

    bound, lock = prepare()
    folder.mkdir(parents=True, exist_ok=resume)
    scratch = ROOT / "scratch"
    scratch.mkdir(exist_ok=True)
    with (scratch / "deadline.lock").open("a") as stream, registered(), runs.register():
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = folder / "starts.json"
        finish = folder / "complete.json"
        if finish.exists():
            raise ValueError("completed campaign")
        if not resume:
            save(manifest, dict(bound=bound, events=[]))
        log = read(manifest)
        if log["bound"] != bound:
            raise ValueError("different campaign")
        points = controls(bound["comparison"], bound["baseline"])
        for i, (p, s, _, rule, limit) in enumerate(conditions(points)):
            key = job(i, p, s, rule, limit)
            path = folder / f"run-{i:03d}.json.gz"
            original = evidence.episode((p, s, f.CANDIDATE), bound["comparison"])
            past = [e for e in log["events"] if e["job"]["index"] == i]
            if path.exists():
                if not past:
                    raise ValueError("unexpected budget record")
                last = past[-1]
                obj = verify_one(path, last, lock, key, original, limit)
                if last["state"] == "started":
                    last.update(state="recovered", hash=file_hash(path), wall_s=obj["cpu_wall_s"])
                    save(manifest, log)
                continue
            if any(e["state"] in ("complete", "recovered") for e in past):
                raise ValueError("missing budget record")
            if past and past[-1]["state"] == "started":
                past[-1].update(state="interrupted", wall_s=None)
            event = dict(job=key, state="started")
            log["events"].append(event)
            save(manifest, log)
            start = time.monotonic()
            try:
                sc = evidence.scenario(p, s, f.CANDIDATE)
                value = deadline.simulate(sc, limit)
                match(value, original, limit)
                inputs.pack(
                    path,
                    dict(
                        job=key,
                        lock=lock,
                        run=value,
                        digest=digest(value),
                        cpu_wall_s=time.monotonic() - start,
                    ),
                )
                event.update(state="complete", hash=file_hash(path))
            except BaseException as exc:
                event.update(state="failed", error=type(exc).__name__)
                raise
            finally:
                event.update(wall_s=time.monotonic() - start)
                save(manifest, log)
            print(
                i + 1, p, s, rule, limit.archive_uses, value["receipt"]["returned_cap"], flush=True
            )
        save(finish, dict(lock=lock, journal=digest(log)))


def review(folder, *, replay=False):
    bound, lock = prepare()
    journal = read(folder / "starts.json")
    if journal["bound"] != bound or read(folder / "complete.json") != dict(
        lock=lock, journal=digest(journal)
    ):
        raise ValueError("different budget study")
    matched = matched_rows()
    completed = []
    counts = Counter()
    with registered(), runs.register():
        points = controls(bound["comparison"], bound["baseline"])
        jobs = list(conditions(points))
        for event in journal["events"]:
            i = len(completed)
            if i >= len(jobs):
                raise ValueError("surplus worker record")
            p, s, _, rule, limit = jobs[i]
            if event["job"] != job(i, p, s, rule, limit):
                raise ValueError("different worker job")
            state = event["state"]
            if state in ("complete", "recovered"):
                completed.append(event)
            elif state not in ("failed", "interrupted"):
                raise ValueError("open attempt")
            counts[state] += 1
            if state == "interrupted":
                if event["wall_s"] is not None:
                    raise ValueError("unexpected interruption time")
            elif not 0 < event["wall_s"] < math.inf:
                raise ValueError("wrong wall price")
        if len(completed) != 115 or set(folder.glob("*.json.gz")) != {
            folder / f"run-{j:03d}.json.gz" for j in range(115)
        }:
            raise ValueError("missing run or extra budget output")
        rows = []
        for i, (p, s, ref, rule, limit) in enumerate(jobs):
            key = job(i, p, s, rule, limit)
            original = evidence.episode((p, s, f.CANDIDATE), bound["comparison"])
            obj = verify_one(
                folder / f"run-{i:03d}.json.gz", completed[i], lock, key, original, limit
            )
            if replay:
                trial = deadline.simulate(evidence.scenario(p, s, f.CANDIDATE), limit)
                if digest(trial) != obj["digest"]:
                    raise ValueError("budget simulation changed")
            rows.append(compare(p, s, bound["baseline"], ref, rule, obj["run"], matched))
    billed = math.fsum(e["wall_s"] for e in journal["events"] if e["wall_s"] is not None)
    cases = {
        price_name(h): assess(
            [
                x
                for x in rows
                if x["rule"] == "half_of_fixed_agent" and x["archive"] == price_name(h)
            ]
        )
        for h in HORIZONS
    }
    return dict(
        lock=lock,
        scope="simulation, instantaneous cancellation, archive preflight",
        baseline=bound["baseline"],
        gpu_action="keep",
        runs=len(rows),
        attempts=dict(counts),
        known_cpu_wall_s=billed,
        unknown_remainders=counts["recovered"] + counts["interrupted"],
        modeled_worker_ns=sum(x["paid_ns"] for x in rows),
        same_allowance=assess([x for x in rows if x["rule"] == "same_allowance"]),
        half_of_fixed_agent=cases,
    ), rows


def write(folder, output, *, replay=False):
    if output.exists():
        raise FileExistsError("use a fresh report directory")
    summary, rows = review(folder, replay=replay)
    output.mkdir(parents=True)
    table(output / "scenarios.csv", rows)
    save(output / "summary.json", summary)
    return summary


def verify(*, replay=False):
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        tmp = Path(d) / "reports"
        summary = write(TRACES, tmp, replay=replay)
        for name in ("scenarios.csv", "summary.json"):
            if (tmp / name).read_bytes() != (RESULTS / name).read_bytes():
                raise ValueError("incorrect worker deadline report")
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--generate", action="store_true", help="execute the registered 115 budgets")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--traces", type=Path, default=TRACES)
    p.add_argument("--out", type=Path)
    p.add_argument(
        "--replay", action="store_true", help="also rerun the optimizer against the deadline"
    )
    args = p.parse_args()
    if args.generate:
        if args.replay or args.out:
            p.error("generate and audit separately")
        generate(args.traces, args.resume)
    else:
        if args.resume or (args.traces != TRACES and not args.out):
            p.error("use --resume only with --generate, provide --out for alternate traces")
        result = (
            write(args.traces, args.out, replay=args.replay)
            if args.out
            else verify(replay=args.replay)
        )
        print("Half allowance", result["half_of_fixed_agent"]["available"])
