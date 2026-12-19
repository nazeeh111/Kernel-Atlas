"""Independent, checkpointed functional rebuilds of every matched nomination."""

from __future__ import annotations

import argparse
import json
import math
import time
from hashlib import sha256
from pathlib import Path

from atlas import host, ir
from atlas.checks import equivalent, verify_cases
from atlas.core import OPS, ROOT, SCHEDULES, Task, atomic, digest, file_hash, read, save
from atlas.metrics import numeric
from atlas.simulator import load_tasks
from scripts.ptx import inspect
from stability.inputs import TRACES, check, jobsets, pack, unpack

STAGES = ("sanitize", "ir")
TASKS = {t.id: t for t in load_tasks("test")}


def requests(cap, stage, submitted):
    if cap not in (8, 16) or stage not in STAGES:
        raise ValueError("unknown checkpoint")
    seed = 5631100 + cap * 10000 + 5000 * STAGES.index(stage)
    pairs = sorted({(TASKS[t].op, code) for t, code in submitted})
    jobs = list(host.hidden(pairs, seed))
    for op, code in pairs:
        extent = SCHEDULES[code].block * SCHEDULES[code].width
        for k in (extent - 1, extent, extent + 1):
            for stride in (1, 2, 3):
                depth = 17 if op in OPS[:2] else 1
                jobs.append(
                    (
                        Task(op, 1, k, depth, stride),
                        code,
                        seed + len(jobs),
                        stride + 1,
                        0,
                    )
                )
    for t, code in submitted:
        jobs.append((TASKS[t], code, seed + len(jobs), 0, 0))
    return seed, pairs, jobs


def batches(jobs):
    # Keep the per-process watchdog independent of the number of candidates.
    batch, load = [], 0
    for task in jobs:
        t = task[0]
        units = t.rows * t.cols * (1 + t.inner / 16)
        if batch and (load + units > 5500000 or len(batch) >= 500):
            yield batch
            batch, load = [], 0
        load += units
        batch.append(task)
    if batch:
        yield batch


def verify_build(pairs, proof, stage, assembly):
    b = proof["build"]
    if stage == "sanitize":
        registry = [
            f'{{{OPS.index(op)}, "{code}", candidate<{OPS.index(op)},{SCHEDULES[code].block},{SCHEDULES[code].width},{SCHEDULES[code].striped}>}},'
            for op, code in pairs
        ]
        if (
            b["registry"] != digest(registry)
            or b["host_source"] != file_hash(ROOT / "kernels/host.cpp")
            or b["lane_source"] != file_hash(ROOT / "kernels/lane.cuh")
            or not {
                "-DATLAS_AUDIT",
                "-fsanitize=address,undefined",
                "-fno-sanitize-recover=all",
                "-ffp-contract=off",
                "-fno-fast-math",
            }
            <= set(b["flags"])
        ):
            raise ValueError("unverified host build")
    elif (
        b["engine"] != "clang-cuda-device-ir"
        or b["kernels"] != len(pairs)
        or b["unit"] != sha256(ir.unit(pairs).encode()).hexdigest()
        or b["sdk_shim"] != file_hash(ROOT / "kernels/frontend.h")
        or b["ptx"] != file_hash(assembly)
        or "--cuda-device-only" not in b["flags"]
        or "-ffp-contract=off" not in b["flags"]
    ):
        raise ValueError("wrong device compilation")
    if stage == "ir":
        if "ptx_compiler" not in b:
            raise ValueError("missing compiler digest")
        raw = proof["device_ir"]
        decls, bridge = ir.bridge(pairs)
        if (
            b["ir"] != sha256(raw.encode()).hexdigest()
            or b["host_ir"] != sha256(ir.lower_to_host(raw, pairs).encode()).hexdigest()
            or b["bridge"] != sha256(bridge.encode()).hexdigest()
            or proof["prototypes"] != sha256(decls.encode()).hexdigest()
        ):
            raise ValueError("device, adapted IR, prototypes or bridge mismatch")
        hashes = (b["binary"], b["ptx_compiler"], proof["object"])
    else:
        hashes = (b["binary"],)
    for h in hashes:
        if len(h) != 64 or any(c not in "0123456789abcdef" for c in h):
            raise ValueError("invalid build identity")


def verify_files(directory, pairs, stage, proof, llc):
    """Verify the actual retained files at the point of use. Never execute on readback."""
    b = proof["build"]
    if stage == "ir":
        if "ptx_compiler" not in b or file_hash(llc) != b["ptx_compiler"]:
            raise ValueError("unbound LLVM compiler")
        expected = {
            "kernels.cu": b["unit"],
            "device.ll": b["ir"],
            "host.ll": b["host_ir"],
            "registry.inc": b["bridge"],
            "kernels.ptx": b["ptx"],
            "replay": b["binary"],
            "prototypes.h": proof["prototypes"],
            "lanes.o": proof["object"],
        }
    elif stage == "sanitize":
        registry = [
            f'{{{OPS.index(op)}, "{code}", candidate<{OPS.index(op)},{SCHEDULES[code].block},{SCHEDULES[code].width},{SCHEDULES[code].striped}>}},'
            for op, code in pairs
        ]
        expected = {
            "registry.inc": sha256(("\n".join(registry) + "\n").encode()).hexdigest(),
            "checker": b["binary"],
        }
    else:
        raise ValueError("unknown compiler stage")
    for filename, identity in expected.items():
        path = directory / filename
        if path.is_symlink() or not path.is_file() or file_hash(path) != identity:
            raise ValueError("retained " + filename + " changed")
    return digest(expected)


def audit_journal(log, root, stages):
    """Identify completed builds and charge every observed start, including retries."""
    if log["lock"] != root:
        raise ValueError("changed build lock")
    charged = []
    completed = {}
    for i, e in enumerate(log["events"]):
        if (
            e["id"] != i
            or len(completed) >= len(stages)
            or e["stage"] != stages[len(completed)]
        ):
            raise ValueError("wrong build order")
        if e["state"] not in ("complete", "failed", "interrupted", "recovered"):
            raise ValueError("unresolved build")
        if (
            not numeric(e["known_s"])
            or e["known_s"] < 0
            or (e["state"] not in ("interrupted", "recovered") and e["known_s"] == 0)
        ):
            raise ValueError("missing elapsed time")
        charged.append(e["known_s"])
        if e["state"] in ("complete", "recovered"):
            completed[e["stage"]] = e
    if len(completed) != len(stages):
        raise ValueError("missing build")
    cost = {
        "starts": len(charged),
        "known_wall_s": math.fsum(charged),
        "failed": sum(e["state"] == "failed" for e in log["events"]),
        "unknown_remainders": sum(
            e["state"] in ("interrupted", "recovered") for e in log["events"]
        ),
        "journal_sha256": digest(log),
    }
    return completed, cost


def verify_retained(folder, work, llc, root):
    completed, _ = audit_journal(
        read(folder / "starts.json"),
        root,
        ["sanitize-8", "ir-8", "sanitize-16", "ir-16"],
    )
    table = jobsets()
    for stem, e in completed.items():
        path = folder / (stem + ".json.gz")
        if file_hash(path) != e["receipt"]:
            raise ValueError("replaced proof")
        proof = unpack(path)
        stage, number = stem.split("-")
        cap = int(number)
        _, pairs, _ = requests(cap, stage, table[cap])
        current = verify_files(work / str(e["id"]), pairs, stage, proof, llc)
        if current != e["retained"] or current != proof["retained"]:
            raise ValueError("different compiled files")


def stage_check(folder, root, cap, stage, submitted, full):
    stem = f"{stage}-{cap}"
    proof = unpack(folder / (stem + ".json.gz"))
    assembly = folder / (stem + ".ptx")
    seed, pairs, jobs = requests(cap, stage, submitted)
    if proof["request"] != digest([root, cap, stage, seed, pairs, submitted]):
        raise ValueError("wrong rebuild cohort")
    verify_build(pairs, proof, stage, assembly)
    sanitized = stage == "sanitize"
    total = verify_cases(proof["cases"], jobs, sanitized=sanitized)
    charges = [proof["build"]["seconds" if sanitized else "build_s"], *proof["check_s"]]
    nptx = 0
    if not sanitized:
        charges.append(proof["interpret_s"])
        x = proof["assembly"]
        if full:
            equivalent(x, inspect(assembly.read_text(), pairs, seed + 9000))
        if (
            x["seed"] != seed + 9000
            or x["sha256"] != file_hash(assembly)
            or set(x["entries"]) != {ir.identifier(op, code) for op, code in pairs}
        ):
            raise ValueError("wrong PTX entry set")
        for op, code in pairs:
            entry = x["entries"][ir.identifier(op, code)]
            if (entry["op"], entry["code"], len(entry["cases"])) != (op, code, 4):
                raise ValueError("wrong PTX metadata")
            for c in entry["cases"]:
                if (
                    not numeric(c["max_error_fraction"])
                    or not 0 <= c["max_error_fraction"] <= 1
                ):
                    raise ValueError("invalid assembly result")
                nptx += 1
    if len(proof["check_s"]) != len(list(batches(jobs))) or not all(
        numeric(t) and t > 0 for t in charges
    ):
        raise ValueError("incomplete rebuild charge")
    return {
        "cap": cap,
        "stage": stage,
        "programs": len(pairs),
        "functional_cases": total,
        "full_sizes": len(submitted),
        "boundary_cases": 9 * len(pairs),
        "ptx_cases": nptx,
        "cpu_wall_s": math.fsum(charges),
        "max_error_fraction": max(c["error_over_bound"] for c in proof["cases"]),
        "receipt": file_hash(folder / (stem + ".json.gz")),
        "retained": proof["retained"],
    }


def review(folder, root, *, full=False):
    submitted = jobsets()
    rows = [
        stage_check(folder, root, cap, stage, submitted[cap], full)
        for cap in (8, 16)
        for stage in STAGES
    ]
    completed, cost = audit_journal(
        read(folder / "starts.json"),
        root,
        ["sanitize-8", "ir-8", "sanitize-16", "ir-16"],
    )
    for row in rows:
        original = completed[str(row["stage"]) + "-" + str(row["cap"])]
        if (
            original["receipt"] != row["receipt"]
            or original["retained"] != row["retained"]
            or original["known_s"] + 1e-6 < row["cpu_wall_s"]
        ):
            raise ValueError("unbound receipt or missing cost")
    result = {
        "attempts": cost,
        "scope": "fresh host safety, device IR and functional PTX only",
        "stages": rows,
        "gpu_action": "keep",
    }
    for k in (
        "functional_cases",
        "full_sizes",
        "boundary_cases",
        "ptx_cases",
        "cpu_wall_s",
    ):
        result[k] = sum(r[k] for r in rows)
    return result


def build_stage(out, folder, root, cap, stage, submitted, llc, tick):
    stem = f"{stage}-{cap}"
    out.mkdir()
    seed, pairs, jobs = requests(cap, stage, submitted)
    request = digest([root, cap, stage, seed, pairs, submitted])
    sanitized = stage == "sanitize"
    print(stem, "programs", len(pairs), "cases", len(jobs), flush=True)
    if sanitized:
        exe, build = host.build(pairs, out, audit=True)
    else:
        exe, build = ir.compile_ir(pairs, out, llc)
    proof = {"request": request, "build": build, "cases": [], "check_s": []}
    if not sanitized:
        proof["device_ir"] = (out / "device.ll").read_text()
        proof["prototypes"] = file_hash(out / "prototypes.h")
        proof["object"] = file_hash(out / "lanes.o")
    proof["retained"] = verify_files(out, pairs, stage, proof, llc)
    tick()
    for j, batch in enumerate(batches(jobs)):
        items, elapsed = host.evaluate(exe, batch, audit=sanitized)
        proof["cases"].extend(items)
        proof["check_s"].append(elapsed)
        save(
            out / f"batch-{j}.json",
            {"request": request, "elapsed": elapsed, "cases": items},
        )
        tick()
        print(stem, "checked", len(proof["cases"]), flush=True)
    if not sanitized:
        assembly = (out / "kernels.ptx").read_text()
        started = time.monotonic()
        proof["assembly"] = inspect(assembly, pairs, seed + 9000)
        proof["interpret_s"] = time.monotonic() - started
        atomic(folder / (stem + ".ptx"), assembly)
    verify_cases(proof["cases"], jobs, sanitized=sanitized)
    if proof["retained"] != verify_files(out, pairs, stage, proof, llc):
        raise ValueError("compiler output changed during execution")
    verify_build(pairs, proof, stage, folder / (stem + ".ptx"))
    pack(folder / (stem + ".json.gz"), proof)
    return proof["retained"]


def append_attempt(journal, index, stem, fn):
    event = {
        "id": len(journal["events"]),
        "stage": stem,
        "state": "started",
        "known_s": 0.0,
    }
    journal["events"].append(event)
    save(index, journal)
    start = time.monotonic()

    def tick():
        event["known_s"] = time.monotonic() - start
        save(index, journal)

    try:
        event["retained"] = fn(event["id"], tick)
        event["receipt"] = file_hash(index.parent / (stem + ".json.gz"))
        event["state"] = "complete"
    except BaseException as error:
        event.update(state="failed", error=type(error).__name__)
        raise
    finally:
        tick()


def run(work, folder, llc, resume=False):
    import fcntl

    root = check()
    if not llc.is_file():
        raise ValueError("missing LLVM llc")
    if (folder / "checks.json").exists() or (
        not resume and (folder.exists() or work.exists())
    ):
        raise FileExistsError("inspect existing work before continuing")
    folder.mkdir(parents=True, exist_ok=resume)
    work.mkdir(parents=True, exist_ok=resume)
    with (folder.parent / ("." + folder.name + ".writer")).open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        index = folder / "starts.json"
        if not resume:
            save(index, {"lock": root, "events": []})
        journal = read(index)
        if journal["lock"] != root or (folder / "checks.json").exists():
            raise ValueError("wrong or completed rebuild")
        if journal["events"] and journal["events"][-1]["state"] == "started":
            last = journal["events"][-1]
            path = folder / (last["stage"] + ".json.gz")
            if path.exists():
                proof = unpack(path)
                t = proof["build"].get("build_s", proof["build"].get("seconds"))
                observed = math.fsum(
                    [t, *proof["check_s"], proof.get("interpret_s", 0)]
                )
                last.update(
                    state="recovered",
                    receipt=file_hash(path),
                    retained=proof["retained"],
                    known_s=max(last["known_s"], observed),
                )
            else:
                last["state"] = "interrupted"
            save(index, journal)
        for cap, submitted in jobsets().items():
            for stage in STAGES:
                stem = f"{stage}-{cap}"
                previous = [
                    e
                    for e in journal["events"]
                    if e["stage"] == stem and e["state"] in ("complete", "recovered")
                ]
                if not previous:
                    if (folder / (stem + ".json.gz")).exists():
                        raise ValueError("orphaned build")
                    from functools import partial

                    fn = partial(
                        _execute, work, folder, root, cap, stage, submitted, llc
                    )
                    append_attempt(journal, index, stem, fn)
                row = stage_check(folder, root, cap, stage, submitted, False)
                print(row, flush=True)
        verify_retained(folder, work, llc, root)
        save(folder / "checks.json", review(folder, root))


def _execute(work, folder, root, cap, stage, submitted, llc, index, tick):
    return build_stage(
        work / str(index), folder, root, cap, stage, submitted, llc, tick
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--llc", type=Path)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if args.work or args.out or args.llc or args.resume:
        if (
            not all((args.work, args.out, args.llc))
            or args.out.resolve() == (TRACES / "builds").resolve()
        ):
            p.error("choose a separate --work and --out, and specify --llc")
        run(args.work, args.out, args.llc, args.resume)
    else:
        directory = TRACES / "builds"
        result = review(directory, check(), full=True)
        equivalent(result, json.loads((directory / "checks.json").read_bytes()))
        print(result)
