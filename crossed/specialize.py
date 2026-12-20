"""Compile each selected standalone source for the profile that requested it.

This is a second functional test of the export. Simulated timing cannot
authorize dispatch on a physical device.
"""

from __future__ import annotations

import argparse
import math
import tempfile
import time
from collections import Counter
from functools import partial
from hashlib import sha256
from pathlib import Path

from atlas.archive import load_panel, store_panel
from atlas.checks import equivalent
from atlas.core import ROOT, atomic, digest, emit, file_hash, read, save
from atlas.experiment import flatten, point
from atlas.ir import identifier
from atlas.metrics import numeric
from challenge.runs import stats
from scripts import export, targets
from scripts.report import table
from stability import rebuild as base

from . import evidence, rebuild
from . import frame as f

ARCHES = {"H100": "sm_90", "RTX 4090": "sm_89", "B200": "sm_100", "RTX PRO 6000": "sm_120"}
DEFAULT = ROOT / "traces/specializations"
RELEASE = ROOT / "examples/crossed"


def name(arch, op, code):
    return f"{arch}-{op}-{code}"


def expected(root):
    offered = Counter()
    for p, s in f.DRAWS:
        run = evidence.episode((p, s, f.CANDIDATE), root)
        selected = flatten(run, 16)
        if len(selected) != 24 or len({r["task"] for r in selected}) != 24:
            raise ValueError("incomplete target set")
        for row in selected:
            if row["accepted"]:
                if row["winner"] != row["offered"]:
                    raise ValueError("unverified nomination")
                offered[ARCHES[p], row["op"], row["winner"]] += 1
            elif row["winner"] != "incumbent" or row["speed"] != 1.0:
                raise ValueError("incorrect fallback")
    return offered


def catalog(arch):
    c = load_panel(ROOT / "traces/targets" / arch / "catalog.json.gz")
    if c["target"] != arch or c["seed"] != 244000 + 100 * int(arch[3:]):
        raise ValueError("different prior catalog")
    return c


def verify_proof(proof, root, key, *, full=False):
    arch, op, code = key
    ref = catalog(arch)
    b = proof["build"]
    trial = proof["results"]["atlas_generated"]
    target = identifier(op, code)
    if (
        proof["lock"] != root
        or proof["target"] != arch
        or proof["seed"] != ref["seed"]
        or (trial["op"], trial["code"]) != (op, code)
        or len(trial["cases"]) != 4
        or set(proof["results"]) != {"atlas_generated"}
        or b["source"] != sha256(emit(op, code).encode()).hexdigest()
        or b["shim"] != file_hash(ROOT / "kernels/frontend.h")
        or b["ptx"] != sha256(proof["assembly"].encode()).hexdigest()
        or b["ir"] != sha256(proof["ir"].encode()).hexdigest()
        or not all(numeric(x) and x > 0 for x in (b["compile_s"], proof["interpret_s"]))
        or b["options"] != ref["build"]["options"]
        or b["flags"] != ref["build"]["flags"]
    ):
        raise ValueError("inconsistent standalone translation unit")
    equivalent(ref["checks"][target]["cases"], trial["cases"])
    if full:
        regenerated = targets.inspect(
            proof["assembly"], arch, {"atlas_generated": (op, code)}, proof["seed"]
        )
        equivalent(regenerated, proof["results"])
    return b["compile_s"] + proof["interpret_s"]


def retained(proof, work, llc):
    current = {
        k: file_hash(work / ("module." + ext))
        for k, ext in (("source", "cu"), ("ir", "ll"), ("ptx", "ptx"))
    }
    current["llc"] = file_hash(llc)
    if any(proof["build"][k] != v for k, v in current.items()):
        raise ValueError("standalone output changed")
    return digest(current)


def compile_one(root, key, folder, work, llc, index, tick):
    arch, op, code = key
    out = work / str(index)
    out.mkdir()
    src = emit(op, code)
    build, ptx = targets.compile_text(src, arch, out, llc)
    tick()
    seed = catalog(arch)["seed"]
    start = time.monotonic()
    results = targets.inspect(ptx, arch, {"atlas_generated": (op, code)}, seed)
    took = time.monotonic() - start
    proof = dict(
        lock=root,
        target=arch,
        seed=seed,
        build=build,
        assembly=ptx,
        ir=(out / "module.ll").read_text(),
        results=results,
        interpret_s=took,
    )
    proof["retained"] = retained(proof, out, llc)
    verify_proof(proof, root, key)
    store_panel(folder / (name(*key) + ".json.gz"), proof)
    return proof["retained"]


def verify(root, folder=DEFAULT, *, full=False):
    requested = expected(root)
    names = [name(*k) for k in sorted(requested)]
    if {p.name for p in folder.glob("*.json.gz")} != {x + ".json.gz" for x in names}:
        raise ValueError("missing or extra standalone program")
    complete, bill = base.audit_journal(read(folder / "starts.json"), root, names)
    rows = []
    for key, n in sorted(requested.items()):
        stem = name(*key)
        entry = complete[stem]
        path = folder / (stem + ".json.gz")
        proof = load_panel(path)
        seconds = verify_proof(proof, root, key, full=full)
        if (
            entry["receipt"] != file_hash(path)
            or entry["retained"] != proof["retained"]
            or seconds > entry["known_s"] + 1.0e-6
        ):
            raise ValueError("missing cost or receipt")
        rows.append(
            dict(
                target=key[0],
                op=key[1],
                schedule=key[2],
                uses=n,
                seconds=seconds,
                source=proof["build"]["source"],
                ptx=proof["build"]["ptx"],
                receipt=entry["receipt"],
            )
        )
    return dict(
        gpu_action="keep",
        scope="standalone device compilation and PTX interpretation on host",
        builds=rows,
        attempts=bill,
        programs=len({r["source"] for r in rows}),
        admissions=sum(requested.values()),
        target_builds=len(names),
        ptx_cases=4 * len(names),
        cpu_wall_s=math.fsum(r["seconds"] for r in rows),
    )


def build(root, folder, work, llc, resume):
    import fcntl

    if not llc.is_file() or (folder / "checks.json").exists():
        raise ValueError("require LLVM and a new or interrupted folder")
    keys = sorted(expected(root))
    work.mkdir(exist_ok=resume, parents=True)
    folder.mkdir(exist_ok=resume, parents=True)
    with (work / "writer.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        log = folder / "starts.json"
        if not resume:
            save(log, dict(lock=root, events=[]))
        journal = read(log)
        if journal["lock"] != root or (folder / "checks.json").exists():
            raise ValueError("changed or complete experiment")
        for i, key in enumerate(keys):
            stem = name(*key)
            path = folder / (stem + ".json.gz")
            events = [e for e in journal["events"] if e["stage"] == stem]
            if events and events[-1]["state"] == "started":
                e = events[-1]
                if path.exists():
                    obj = load_panel(path)
                    t = verify_proof(obj, root, key, full=True)
                    e.update(
                        state="recovered",
                        receipt=file_hash(path),
                        known_s=max(t, e["known_s"]),
                        retained=obj["retained"],
                    )
                else:
                    e["state"] = "interrupted"
                save(log, journal)
            if not any(e["state"] in ("complete", "recovered") for e in events):
                if path.exists():
                    raise ValueError("orphaned translation unit")
                base.append_attempt(
                    journal, log, stem, partial(compile_one, root, key, folder, work, llc)
                )
            done = next(
                e
                for e in journal["events"]
                if e["stage"] == stem and e["state"] in ("complete", "recovered")
            )
            obj = load_panel(path)
            verify_proof(obj, root, key)
            if (
                done["receipt"] != file_hash(path)
                or retained(obj, work / str(done["id"]), llc) != done["retained"]
            ):
                raise ValueError("unbound build")
            print(i + 1, "of", len(keys), stem, flush=True)
        save(folder / "checks.json", verify(root, folder))


def export_choices(run, proof):
    """The earlier exporter expects direct task attribution, before shared-prefix pricing."""
    direct = point(run, 16)
    charged = stats(run, 16)
    for k, value in direct.items():
        if k not in ("marginal_first_seconds", "cold_first_seconds"):
            equivalent(value, charged[k])
    equivalent(charged["first_task_attributed_s"], direct["marginal_first_seconds"])
    if charged["marginal_first_seconds"] + 1e-9 < charged["first_task_attributed_s"]:
        raise ValueError("omitted first-task charge")
    return export.selected(run, direct, dict(proof=proof), 16)


def materialize(root, folder, destination, *, full=False):
    checked = verify(root, folder, full=full)
    equivalent(checked, read(folder / "checks.json"))
    proof = load_panel(rebuild.DEFAULT / "ir-16.json.gz")
    audit = load_panel(rebuild.DEFAULT / "sanitize-16.json.gz")
    # Bind to the complete checkpoint union. Validate both build identities and all cases.
    reviewed = rebuild.review(root)
    safe = {(x["task"], x["code"]): x for x in audit["cases"]}
    entries = {(x["target"], x["op"], x["schedule"]): x for x in checked["builds"]}
    files = {}
    decisions = []
    for p, s in f.DRAWS:
        run = evidence.episode((p, s, f.CANDIDATE), root)
        programs, choices = export_choices(run, proof)
        files.update(programs)
        for row in choices:
            task = row["task"]
            code = row["simulated_selection"]
            item = dict(
                profile=p,
                seed=s,
                task=task["id"],
                op=task["op"],
                split=task["split"],
                simulated_selection=code,
                simulated_speed=row["simulated_speed"],
                source=row["source"],
                block_x=row.get("block_x"),
                grid_x=row.get("grid_x"),
                sha256=row.get("sha256"),
                ir_seed=row.get("ir_seed"),
                max_error_over_bound=row.get("max_error_over_bound"),
                sanitizer_seed=None,
                target=ARCHES[p],
                standalone_ptx=None,
                gpu_action="keep",
            )
            if row["source"]:
                test = safe[task["id"], code]
                entry = entries[ARCHES[p], task["op"], code]
                if (
                    not test["unique_writes"]
                    or not test["guards"]
                    or test["dispatch"] != row["dispatch_id"]
                    or row["sha256"] != entry["source"]
                    or row["sha256"] != test["candidate_sha256"]
                ):
                    raise ValueError("inconsistent checks for export")
                item.update(sanitizer_seed=test["seed"], standalone_ptx=entry["ptx"])
            decisions.append(item)
    if (
        len(files) != checked["programs"]
        or len(decisions) != 552
        or sum(d["source"] is not None for d in decisions) != checked["admissions"]
    ):
        raise ValueError("incomplete release")
    destination.mkdir(parents=True, exist_ok=False)
    for filename, code in files.items():
        atomic(destination / filename, code)
    table(destination / "selections.csv", decisions)
    manifest = dict(
        lock=root,
        policy=f.CANDIDATE,
        cap=16,
        gpu_action="keep",
        admissions=checked["admissions"],
        checkpoint_receipts=[x["receipt"] for x in reviewed["stages"] if x["cap"] == 16],
        targets=checked["target_builds"],
        files={p.name: file_hash(p) for p in sorted(destination.iterdir())},
    )
    save(destination / "manifest.json", manifest)
    return manifest


def check_release(root, *, full=False):
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        dest = Path(tmp) / "archive"
        manifest = materialize(root, DEFAULT, dest, full=full)
        if {x.name: x.read_bytes() for x in dest.iterdir()} != {
            x.name: x.read_bytes() for x in RELEASE.iterdir()
        }:
            raise ValueError("changed CUDA export or selection")
        return manifest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--out", type=Path, default=DEFAULT, help="directory for standalone build proofs"
    )
    p.add_argument("--work", type=Path)
    p.add_argument("--llc", type=Path)
    p.add_argument("--emit", type=Path, help="new directory for the CUDA release")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    root = f.check()
    if args.llc or args.work or args.resume:
        if args.emit or not args.llc or not args.work:
            p.error("give --work and --llc for new builds, use --emit separately")
        build(root, args.out, args.work, args.llc, args.resume)
    elif args.emit:
        print(materialize(root, args.out, args.emit, full=True))
    elif args.out != DEFAULT:
        result = verify(root, args.out, full=True)
        equivalent(result, read(args.out / "checks.json"))
        print(result["target_builds"], "standalone builds")
    else:
        print(check_release(root, full=True))
