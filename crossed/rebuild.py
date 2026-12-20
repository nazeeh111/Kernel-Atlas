"""Recompile the union of nominations at each checkpoint, with no search feedback."""

from __future__ import annotations

import argparse
import math
import time
from functools import partial
from pathlib import Path

from atlas import host, ir
from atlas.checks import equivalent, verify_cases
from atlas.core import OPS, SCHEDULES, Task, atomic, digest, file_hash, read, save
from atlas.metrics import numeric
from scripts.ptx import inspect
from stability import rebuild as base
from stability.inputs import pack, unpack

from . import frame as f
from .evidence import jobs

DEFAULT = f.TRACES / "builds"
STEPS = tuple((c, s) for c in f.CAPS for s in base.STAGES)


def request(cap, stage, submitted):
    if (cap, stage) not in STEPS or not submitted or submitted != sorted(set(submitted)):
        raise ValueError("unknown stage or ambiguous set")
    seed = 7241000 + 10000 * cap + 5000 * base.STAGES.index(stage)
    pairs = sorted({(base.TASKS[t].op, k) for t, k in submitted})
    cases = list(host.hidden(pairs, seed))
    for op, code in pairs:
        extent = SCHEDULES[code].block * SCHEDULES[code].width
        for n in (extent - 1, extent, extent + 1):
            for stride in (1, 2, 3):
                shape = Task(op, 1, n, 17 if op in OPS[:2] else 1, stride)
                cases.append((shape, code, seed + len(cases), 1 + stride, 0))
    for t, code in submitted:
        cases.append((base.TASKS[t], code, seed + len(cases), 0, 0))
    return seed, pairs, cases


def plan(root, cap, stage, submitted):
    seed, pairs, cases = request(cap, stage, submitted)
    key = digest([root, cap, stage, seed, pairs, [(t.id, k, n, i, r) for t, k, n, i, r in cases]])
    return key, seed, pairs, cases


def compile_stage(work, folder, llc, root, cap, stage, submitted, attempt, tick):
    out = work / str(attempt)
    out.mkdir()
    stem = f"{stage}-{cap}"
    tag, seed, pairs, cases = plan(root, cap, stage, submitted)
    print(stem, len(pairs), "programs", len(cases), "cases", flush=True)
    safety = stage == "sanitize"
    exe, build = host.build(pairs, out, audit=True) if safety else ir.compile_ir(pairs, out, llc)
    proof = dict(request=tag, build=build, cases=[], check_s=[])
    if not safety:
        proof.update(
            device_ir=(out / "device.ll").read_text(),
            prototypes=file_hash(out / "prototypes.h"),
            object=file_hash(out / "lanes.o"),
        )
    proof["retained"] = base.verify_files(out, pairs, stage, proof, llc)
    tick()
    for i, batch in enumerate(base.batches(cases)):
        rows, seconds = host.evaluate(exe, batch, audit=safety)
        verify_cases(rows, batch, sanitized=safety)
        proof["cases"].extend(rows)
        proof["check_s"].append(seconds)
        save(out / f"batch-{i}.json", dict(request=tag, rows=rows, seconds=seconds))
        tick()
        print(stem, len(proof["cases"]), "of", len(cases), flush=True)
    target = folder / (stem + ".ptx")
    if not safety:
        text = (out / "kernels.ptx").read_text()
        start = time.monotonic()
        proof["assembly"] = inspect(text, pairs, seed + 9000)
        proof["interpret_s"] = time.monotonic() - start
        atomic(target, text)
        tick()
    if base.verify_files(out, pairs, stage, proof, llc) != proof["retained"]:
        raise ValueError("compiled files changed during test")
    verify_cases(proof["cases"], cases, sanitized=safety)
    base.verify_build(pairs, proof, stage, target)
    pack(folder / (stem + ".json.gz"), proof)
    return proof["retained"]


def timing(proof):
    build = proof["build"]
    times = [build.get("seconds", build.get("build_s")), *proof["check_s"]]
    if "assembly" in proof:
        times.append(proof["interpret_s"])
    if not all(numeric(t) and t > 0 for t in times):
        raise ValueError("unpriced verification")
    return math.fsum(times)


def check_stage(root, cap, stage, submitted, folder, event, *, full=False, work=None, llc=None):
    tag, seed, pairs, cases = plan(root, cap, stage, submitted)
    stem = f"{stage}-{cap}"
    source = folder / (stem + ".json.gz")
    assembly = folder / (stem + ".ptx")
    proof = unpack(source)
    if (
        event["stage"] != stem
        or event["receipt"] != file_hash(source)
        or event["retained"] != proof["retained"]
        or proof["request"] != tag
        or len(proof["check_s"]) != len(list(base.batches(cases)))
        or event["known_s"] + 1.0e-6 < timing(proof)
    ):
        raise ValueError("unbound or mispriced check")
    base.verify_build(pairs, proof, stage, assembly)
    if work is not None:
        current = base.verify_files(work / str(event["id"]), pairs, stage, proof, llc)
        if current != proof["retained"]:
            raise ValueError("retained build changed")
    count = verify_cases(proof["cases"], cases, sanitized=stage == "sanitize")
    interpretations = 0
    if stage == "ir":
        ptx = proof["assembly"]
        if full:
            equivalent(ptx, inspect(assembly.read_text(), pairs, seed + 9000))
        if (
            ptx["seed"] != seed + 9000
            or ptx["sha256"] != file_hash(assembly)
            or set(ptx["entries"]) != {ir.identifier(*p) for p in pairs}
        ):
            raise ValueError("incorrect PTX checkpoint")
        for op, k in pairs:
            e = ptx["entries"][ir.identifier(op, k)]
            if e["op"] != op or e["code"] != k or len(e["cases"]) != 4:
                raise ValueError("wrong program")
            for c in e["cases"]:
                if not numeric(c["max_error_fraction"]) or not 0 <= c["max_error_fraction"] <= 1:
                    raise ValueError("invalid functional PTX result")
                interpretations += 1
    elif "assembly" in proof:
        raise ValueError("unexpected assembly lane")
    return dict(
        cap=cap,
        stage=stage,
        seed=seed,
        programs=len(pairs),
        full_sizes=len(submitted),
        boundary_cases=9 * len(pairs),
        cases=count,
        ptx_cases=interpretations,
        max_error_fraction=max(x["error_over_bound"] for x in proof["cases"]),
        cpu_wall_s=timing(proof),
        receipt=event["receipt"],
    )


def summary(root, panel, totals, folder=DEFAULT, *, full=False, work=None, llc=None):
    names = [f"{s}-{c}" for c, s in STEPS]
    complete, bill = base.audit_journal(read(folder / "starts.json"), root, names)
    rows = [
        check_stage(
            root, c, s, panel[c], folder, complete[f"{s}-{c}"], full=full, work=work, llc=llc
        )
        for c, s in STEPS
    ]
    totals_checked = {
        k: sum(x[k] for x in rows)
        for k in ("cases", "boundary_cases", "full_sizes", "ptx_cases", "cpu_wall_s")
    }
    return dict(
        stages=rows,
        nominations=totals,
        verification=bill,
        **totals_checked,
        gpu_action="keep",
        scope="host sanitizers, adapted CUDA IR and functional PTX",
    )


def review(root, folder=DEFAULT, *, full=False):
    got = summary(root, *jobs(root), folder, full=full)
    equivalent(read(folder / "checks.json"), got)
    return got


def build(root, work, folder, llc, resume):
    import fcntl

    if (folder / "checks.json").exists() or not llc.is_file():
        raise ValueError("already completed or missing LLVM compiler")
    panel, totals = jobs(root)
    work.mkdir(exist_ok=resume, parents=True)
    folder.mkdir(exist_ok=resume, parents=True)
    with (work / "writer.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        index = folder / "starts.json"
        if not resume:
            save(index, dict(lock=root, events=[]))
        log = read(index)
        if log["lock"] != root or (folder / "checks.json").exists():
            raise ValueError("incorrect or complete study")
        # A durable proof after a lost process can be validated without rerunning the work.
        if log["events"] and log["events"][-1]["state"] == "started":
            e = log["events"][-1]
            path = folder / (e["stage"] + ".json.gz")
            if path.exists():
                obj = unpack(path)
                e.update(
                    state="recovered",
                    receipt=file_hash(path),
                    retained=obj["retained"],
                    known_s=max(timing(obj), e["known_s"]),
                )
            else:
                e["state"] = "interrupted"
            save(index, log)
        for cap, stage in STEPS:
            stem = f"{stage}-{cap}"
            done = [
                e
                for e in log["events"]
                if e["stage"] == stem and e["state"] in ("complete", "recovered")
            ]
            if not done:
                if (folder / (stem + ".json.gz")).exists():
                    raise ValueError("unexpected receipt without start event")
                fn = partial(compile_stage, work, folder, llc, root, cap, stage, panel[cap])
                base.append_attempt(log, index, stem, fn)
                done = [log["events"][-1]]
            if len(done) != 1:
                raise ValueError("duplicate completion")
            print(
                check_stage(root, cap, stage, panel[cap], folder, done[0], work=work, llc=llc),
                flush=True,
            )
        save(folder / "checks.json", summary(root, panel, totals, folder, work=work, llc=llc))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path)
    p.add_argument("--out", type=Path, default=DEFAULT)
    p.add_argument("--llc", type=Path)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    root = f.check()
    if args.work or args.llc or args.resume:
        if not args.work or not args.llc:
            p.error("fresh checks require --work and --llc")
        build(root, args.work, args.out, args.llc, args.resume)
    else:
        print(review(root, args.out, full=True))
