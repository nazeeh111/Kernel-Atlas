"""Repeat only the final gate and score on the registered offers.

No ordering, source observation, device descriptor, nomination or model request
depends on these observations. The first repetition is kept verbatim. Every
other triplet can be regenerated from the saved stream and pinned environment.
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np

from atlas.archive import load_panel
from atlas.checks import equivalent
from atlas.core import digest, file_hash, read, save
from atlas.experiment import SOURCE
from atlas.simulator import Scenario
from challenge.runs import register
from followup.experiment import registered
from stability import inputs, law, rebuild, validate
from stability.inputs import ASSOCIATIONS, REPS, TASKS

VERSION = "2.3.5"


def stream(case, key, owner):
    data = [
        "repeat-terminal-v1",
        inputs.PREVIOUS,
        case["profile"],
        case["seed"],
        case["cap"],
        key,
        owner,
    ]
    return digest(data)[:32]


def draw(seed, means, noise, n=REPS):
    """Each repetition uses two gates and one statistically disjoint score."""
    if not (
        len(means) == 3
        and all(0 < x < math.inf for x in means)
        and 0 < noise < math.inf
    ):
        raise ValueError("nonpositive or missing time")
    gen = np.random.Generator(np.random.PCG64(int(seed, 16)))
    e = gen.standard_normal((n, 103, 4))
    times = np.exp((e[:, :, :1] + e[:, :, 1:]) * noise) * np.asarray(means)
    if not (np.all(np.isfinite(times)) and times.min() > 0):
        raise ValueError("invalid clock")
    return times


def measure(times):
    if times.ndim != 3 or times.shape[1:] != (103, 3) or len(times) == 0:
        raise ValueError("missing block")
    if not (np.all(np.isfinite(times)) and times.min() > 0):
        raise ValueError("bad durations")
    gates = times[:, :62].reshape(-1, 2, 31, 3)
    ratios = gates[:, :, :, :2] / gates[:, :, :, 2:3]
    eighth = np.partition(ratios, 7, axis=2)[:, :, 7, :]
    accepted = (eighth >= 1.03).all(axis=(1, 2))
    medians = np.partition(times[:, 62:], 20, axis=1)[:, 20, :]
    gains = medians[:, :2].min(axis=1) / medians[:, 2]
    elapsed = times.sum(axis=(1, 2)) * 1.0e-6
    return accepted, gains, elapsed


def original(sc, key, record, cap):
    tid, code = key.split("/")
    task = rebuild.TASKS[tid]
    if sc.invalid(task, code):
        raise ValueError("unbuildable nomination")
    for j, b in enumerate(record["checks"], 1):
        phase = f"gate-{cap}-{j}"
        equivalent(sc.timing(task, code, phase, 31), b["timing_us"])
        equivalent(sc.compile_seconds(task, code, phase), b["compile_s"])
    equivalent(sc.timing(task, code, f"score-{cap}", 41), record["score_us"])
    return [sc.time(task, k) for k in ("vendor", "compiled", code)]


def point_vectors(point, methods, method, association, n=REPS):
    gain = np.ones((n, len(TASKS)))
    mask = np.zeros(n, dtype=np.int64)
    worker = np.full(n, point["worker"] - point["terminal_launch"])
    for j, tid in enumerate(TASKS):
        if tid in point["offered"]:
            key = inputs.offer_key(tid, point["offered"][tid])
            group = methods[key]
            owner = method if association == "separate" else min(group)
            accepted, speed, price = group[owner]
            gain[:, j] = np.where(accepted, speed, 1.0)
            mask += accepted.astype(np.int64) << j
            worker += price
    scores = [
        math.exp(math.fsum(math.log(x) for x in row if x != 1) / 24)
        for row in gain.tolist()
    ]
    return {"mask": mask.tolist(), "speed": scores, "worker": worker.tolist()}


def repeat(root, case, calibration, builds):
    sc = Scenario(case["device"], case["seed"], calibration)
    receipts = {}
    methods = {}
    for key, record in sorted(case["offers"].items()):
        means = original(sc, key, record["original"], case["cap"])
        expected = law.probability(means, sc.noise)
        source = {}
        methods[key] = {}
        for owner in record["owners"]:
            seed = stream(case, key, owner)
            times = draw(seed, means, sc.noise)
            accepted, gain, price = measure(times)
            methods[key][owner] = (accepted, gain, price)
            source[owner] = {
                "seed": seed,
                "triplets": times[0].tolist(),
                "admissions": np.packbits(accepted, bitorder="little").tobytes().hex(),
            }
        receipts[key] = {
            "nominal_us": means,
            "probability": expected,
            "owners": source,
            "original_sha256": record["digest"],
        }
    vectors = {
        mode: {m: point_vectors(v, methods, m, mode) for m, v in case["points"].items()}
        for mode in ASSOCIATIONS
    }
    return {
        "lock": root,
        "builds": builds,
        "repetitions": REPS,
        "numpy": np.__version__,
        "generator": "PCG64 / standard_normal",
        "sigma": sc.noise,
        "scenario": {k: v for k, v in case.items() if k != "offers"},
        "offers": receipts,
        "series": vectors,
    }


def carry(root, prior, case, builds):
    report = inputs.unpack(prior)
    saved = report["panel"]
    if (
        report["digest"] != digest(saved)
        or saved["lock"] != root
        or saved["builds"] != builds
        or saved["repetitions"] != REPS
        or any(
            saved["scenario"][k] != case[k]
            for k in ("profile", "seed", "cap", "choice", "agents", "fixed")
        )
    ):
        raise ValueError("invalid existing panel")
    validate.validate_offers(saved, case, True)
    return report["cpu_wall_s"]


def execute(folder, builddir, work, llc, resume):
    import fcntl

    if np.__version__ != VERSION:
        raise RuntimeError(f"repeat requires NumPy {VERSION}")
    root = inputs.check()
    evidence = read(builddir / "checks.json")
    rebuild.verify_retained(builddir, work, llc, root)
    equivalent(rebuild.review(builddir, root, full=True), evidence)
    builds = digest(evidence)
    folder.mkdir(parents=True, exist_ok=resume)
    # A locked file in the parent keeps unpublished process state out of the data.
    with (folder.parent / ("." + folder.name + ".writer")).open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (folder / "complete.json").exists():
            raise FileExistsError("finished, use independent verification")
        index = folder / "starts.json"
        if resume:
            journal = read(index)
            if journal["lock"] != root or journal["builds"] != builds:
                raise ValueError("changed campaign")
            if journal["events"]:
                last = journal["events"][-1]
                if last["state"] == "started":
                    last["state"] = "interrupted"
                    save(index, journal)
                    print("Prior incomplete start", last["index"], flush=True)
        else:
            journal = {"lock": root, "builds": builds, "events": []}
            save(index, journal)
        summaries = []
        calibration = load_panel(SOURCE)["calibration"]
        with registered(), register():
            for j, case in enumerate(inputs.scenarios()):
                path = folder / f"draw-{j:02d}.json.gz"
                if path.exists():
                    seconds = carry(root, path, case, builds)
                    event = next(
                        v for v in reversed(journal["events"]) if v["index"] == j
                    )
                    if event["state"] == "interrupted":
                        event.update(state="recovered", seconds=seconds)
                        save(index, journal)
                    if (
                        event["state"] not in ("complete", "recovered")
                        or event["seconds"] != seconds
                    ):
                        raise ValueError("unexpected preexisting record")
                else:
                    if any(
                        e["index"] == j and e["state"] in ("complete", "recovered")
                        for e in journal["events"]
                    ):
                        raise ValueError("a completed panel is missing")
                    event = {"index": j, "state": "started"}
                    journal["events"].append(event)
                    save(index, journal)
                    print("Started", j, case["profile"], case["seed"], flush=True)
                    start = time.monotonic()
                    try:
                        result = repeat(
                            root, inputs.checked_case(case), calibration, builds
                        )
                        validate.validate_offers(result, case, True)
                        seconds = time.monotonic() - start
                        inputs.pack(
                            path,
                            {
                                "digest": digest(result),
                                "panel": result,
                                "cpu_wall_s": seconds,
                            },
                        )
                    except Exception as error:
                        event.update(
                            state="failed",
                            error=type(error).__name__,
                            seconds=time.monotonic() - start,
                        )
                        save(index, journal)
                        raise
                    event.update(state="complete", seconds=seconds)
                    save(index, journal)
                summaries.append(
                    {"index": j, "filename": path.name, "sha256": file_hash(path)}
                )
                print("Checkpoint", j, "seconds", round(seconds, 2), flush=True)
        save(
            folder / "complete.json",
            {
                "lock": root,
                "builds": builds,
                "journal": digest(journal),
                "records": summaries,
                "gpu_action": "keep",
                "allocation_gpu_hours": None,
                "new_model_tokens": 0,
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--builds", required=True, type=Path)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--llc", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.out.resolve().is_relative_to((inputs.ROOT / "traces").resolve()):
        parser.error("keep issued traces intact and write to a separate output")
    execute(args.out, args.builds, args.work, args.llc, args.resume)
