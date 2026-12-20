"""Repeat the cap-16 offers. Reuse the eight earlier panels without charging twice."""

from __future__ import annotations

import argparse
import math
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path

from atlas.checks import equivalent
from atlas.core import ROOT, digest, file_hash, read, save
from atlas.metrics import quantile
from challenge.runs import register
from followup.experiment import registered
from scripts import recount
from scripts.report import table
from stability import inputs, summary, validate
from stability.inputs import ASSOCIATIONS, REPS, TASKS, pack, unpack

from . import evidence, readback, rebuild
from . import frame as f
from .criteria import average, compare, winner

PANELS = ROOT / "traces/reconfirmation"
RESULTS = ROOT / "results/reconfirmation"
OLD = inputs.TRACES / "panels"


def coordinates(p):
    return dict(
        speed=p["speed"],
        accepted=p["mask"].bit_count(),
        gpu_seconds=p["worker"],
        tokens=p["tokens"],
        source_seconds=p["source"],
    )


def original(root, p, s, champion):
    """Reconstruct paid prefixes. A repeated terminal launch replaces only itself."""
    points = {}
    submitted = {}
    for m in (f.CANDIDATE, *f.AGENTS):
        cell = p, s, m
        folder, _, dev = f.locate(*cell)
        run = evidence.episode(cell, root)
        price = readback.price(run, folder)[16]
        proposed = {}
        mask = 0
        times = []
        builds = []
        for fam in run["families"]:
            for t in fam["tasks"]:
                for q in t["confirmations"]:
                    if q["checkpoint"] != 16:
                        continue
                    name, code = q["task"], q["code"]
                    if name in proposed:
                        raise ValueError("repeated nomination")
                    proposed[name] = code
                    key = inputs.offer_key(name, code)
                    record = submitted.setdefault(
                        key, dict(owners=[], digest=digest(q), original=q)
                    )
                    if record["digest"] != digest(q):
                        raise ValueError("inconsistent timing for the same program")
                    record["owners"].append(m)
                    if q["accepted"]:
                        mask |= 1 << TASKS.index(name)
                    for b in q["checks"]:
                        builds.append(b["compile_s"])
                        times.append(recount.series(b["timing_us"], 31))
                    times.append(recount.series(q["score_us"], 41))
        if mask.bit_count() != price["accepted"] or len(proposed) != price["offers"]:
            raise ValueError("different nomination set")
        points[m] = dict(
            worker=price["gpu_seconds"],
            source=price["source_seconds"],
            tokens=price["tokens"],
            speed=price["speed"],
            attempts=price["attempts"],
            failures=price["failed"],
            mask=mask,
            offered=proposed,
            terminal_launch=math.fsum(times),
            terminal_build=math.fsum(builds),
        )
    for v in submitted.values():
        v["owners"].sort()
    passed = compare(coordinates(points[f.CANDIDATE]), coordinates(points[champion]))["joint"]
    return dict(
        profile=p,
        seed=s,
        cap=16,
        agents=list(f.AGENTS),
        device=dev,
        choice=f.CANDIDATE,
        fixed=champion,
        was_passed=passed,
        points=points,
        offers=submitted,
    )


def prior_paths():
    complete = read(OLD / "complete.json")
    paths = {}
    for row, case in zip(complete["records"], inputs.scenarios(), strict=True):
        if case["cap"] == 16:
            path = OLD / row["filename"]
            if file_hash(path) != row["sha256"]:
                raise ValueError("earlier clock replay changed")
            paths[case["profile"], case["seed"]] = path
    if len(paths) != 8 or set(paths) != {d for d in f.DRAWS if d[0] in f.PROFILES[2:]}:
        raise ValueError("incomplete original cap-16 panels")
    return paths


def verify_selection(folder):
    from . import report as paired

    paired.complete_files(folder)
    report = read(folder / "summary.json")
    groups = {m: [] for m in f.AGENTS}
    for row in inputs.table(folder / "points.csv"):
        m = row["policy"]
        if m in f.AGENTS and row["checkpoint"] == "16" and row["archive"] == "available":
            groups[m].append(
                dict(
                    profile=row["profile"],
                    seed=int(row["seed"]),
                    speed=float(row["speed"]),
                    accepted=int(row["accepted"]),
                    gpu_seconds=float(row["gpu_seconds"]),
                    tokens=int(row["tokens"]),
                    source_seconds=float(row["source_seconds"]),
                )
            )
    for rows in groups.values():
        if [(r["profile"], r["seed"]) for r in rows] != list(f.DRAWS):
            raise ValueError("incomplete fixed-agent pool")
    champion = winner({m: average(rows) for m, rows in groups.items()})
    if champion != report["uncertainty"]["draw"]["winner"]:
        raise ValueError("cohort-wide ranking changed")
    return champion


def prepare(*, generating=False):
    root = f.check()
    champion = verify_selection(f.OUT)
    report = read(f.OUT / "summary.json")
    if generating:
        # Recreate all published coordinates and formation of the cohort before the first draw.
        from . import report as paired

        rechecked = paired.verify()
        if champion != rechecked["uncertainty"]["draw"]["winner"]:
            raise ValueError("mismatch with the independently priced cohort")
    builds = read(rebuild.DEFAULT / "checks.json")
    if report["lock"] != root or report["checks"] != builds:
        raise ValueError("inconsistent rebuilds")
    equivalent(rebuild.review(root), builds)
    earlier = prior_paths()
    paths = {
        f.HERE / name
        for name in (
            "diagnostics.md",
            "reconfirm.py",
            "readback.py",
            "evidence.py",
            "rebuild.py",
            "report.py",
            "comparison.py",
            "losses.py",
        )
    }
    paths |= {
        *f.OUT.iterdir(),
        rebuild.DEFAULT / "checks.json",
        *earlier.values(),
    }
    paths |= {f.locate(p, s, m)[1] for p, s in f.DRAWS for m in (f.CANDIDATE, *f.AGENTS)}
    bound = dict(
        comparison=root,
        rebuilds=digest(builds),
        champion=champion,
        files=f.file_set(paths),
        repetitions=REPS,
        tail=summary.ALPHA,
        threshold=validate.critical(),
        seed_origin=inputs.PREVIOUS,
        price="replace terminal launch time",
    )
    return root, bound, digest(bound), earlier


def decision_bits(points):
    # The same comparator must supply all coordinates at each repetition.
    chosen = summary.fastest(points, f.AGENTS)
    return chosen, tuple(summary.price_check(points[f.CANDIDATE], points[m]) for m in f.AGENTS)


def agree(left, right):
    if decision_bits(left) != decision_bits(right):
        raise ValueError("replay changed the reference or a strict decision")


def check_panel(panel, case, *, full):
    validate.verify_dimensions(panel)
    recorded = panel["scenario"]
    for k in ("profile", "seed", "cap", "choice", "device", "points"):
        equivalent(recorded[k], case[k])
    if (
        panel["numpy"] != "2.3.5"
        or panel["generator"] != "PCG64 / standard_normal"
        or set(panel["offers"]) != set(case["offers"])
        or set(recorded["agents"]) != set(f.AGENTS)
    ):
        raise ValueError("unknown panel")
    if full:
        from stability import clock

        sc = evidence.scenario(case["profile"], case["seed"], f.CANDIDATE)
        equivalent(sc.noise, panel["sigma"])
    bits = {}
    raw = {}
    first_each = {}
    for k, record in panel["offers"].items():
        q = case["offers"][k]
        original_sha = q["digest"]
        if original_sha != record["original_sha256"] or q["owners"] != sorted(record["owners"]):
            raise ValueError("different proposal")
        mu = record["nominal_us"]
        if full:
            equivalent(mu, clock.original(sc, k, q["original"], 16))
            if abs(validate.gate_law(mu, sc.noise) - record["probability"]) > 2.0e-9:
                raise ValueError("wrong gate probability")
        for owner, rv in record["owners"].items():
            seed = digest(
                ["repeat-terminal-v1", inputs.PREVIOUS, case["profile"], case["seed"], 16, k, owner]
            )[:32]
            value = summary.bitset(rv["admissions"])
            first = validate.scalar(rv["triplets"])
            if rv["seed"] != seed or int(first[0]) != value & 1:
                raise ValueError("wrong stream or first gate")
            bits[k, owner] = value
            first_each[k, owner] = first
            if full:
                raw[k, owner] = validate.replay(seed, mu, sc.noise, rv)
    checked = REPS if full else 1
    for association in ASSOCIATIONS:
        reconstructed = [{} for _ in range(checked)]
        for m, row in case["points"].items():
            result = panel["series"][association][m]
            fixed = row["worker"] - row["terminal_launch"]
            masks = [0] * REPS
            scores = []
            seconds = [fixed] * checked
            for t, code in row["offered"].items():
                k = inputs.offer_key(t, code)
                owner = m if association == "separate" else min(panel["offers"][k]["owners"])
                flag = 1 << TASKS.index(t)
                x = bits[k, owner]
                while x:
                    masks[(x & -x).bit_length() - 1] |= flag
                    x &= x - 1
                if full:
                    gain, fee = raw[k, owner]
                    scores.append(gain.tolist())
                    times = fee.tolist()
                else:
                    keep, gain, fee = first_each[k, owner]
                    scores.append([gain if keep else 1.0])
                    times = [fee]
                seconds = [a + b for a, b in zip(seconds, times, strict=True)]
            if masks != result["mask"]:
                raise ValueError("changed admission mask")
            for i in range(checked):
                # Use the specified suite reduction, preserving exact shared ties.
                speed = math.exp(math.fsum(math.log(col[i]) for col in scores) / len(TASKS))
                validate.close(speed, result["speed"][i])
                validate.close(seconds[i], result["worker"][i])
                reconstructed[i][m] = (
                    speed,
                    masks[i].bit_count(),
                    seconds[i],
                    row["tokens"],
                    row["source"],
                )
        for i, replay in enumerate(reconstructed):
            agree(summary.points(panel, association, i), replay)


def produce(directory, *, resume=False):
    import fcntl

    import numpy as np

    from stability import clock

    if np.__version__ != "2.3.5":
        raise ValueError("requires NumPy 2.3.5")
    root, bound, lock, earlier = prepare(generating=True)
    directory.mkdir(parents=True, exist_ok=resume)
    if (directory / "complete.json").exists():
        raise FileExistsError("completed, use the reader")
    index = directory / "starts.json"
    with (ROOT / "scratch").joinpath("reconfirmation.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not resume:
            save(index, dict(inputs=bound, events=[]))
        journal = read(index)
        if journal["inputs"] != bound or (directory / "complete.json").exists():
            raise ValueError("different or completed diagnostic")
        with registered(), register():
            for j, (p, s) in enumerate(f.DRAWS):
                if (p, s) in earlier:
                    continue
                case = original(root, p, s, bound["champion"])
                path = directory / f"draw-{j:02d}.json.gz"
                events = [x for x in journal["events"] if x["draw"] == j]
                if path.exists():
                    if not events or events[-1]["state"] not in (
                        "complete",
                        "started",
                        "recovered",
                    ):
                        raise ValueError("untracked panel")
                    data = unpack(path)
                    check_panel(data["panel"], case, full=True)
                    if events[-1]["state"] == "started":
                        events[-1].update(
                            state="recovered", known_s=data["cpu_s"], receipt=file_hash(path)
                        )
                        save(index, journal)
                    if events[-1]["receipt"] != file_hash(path):
                        raise ValueError("panel changed")
                    continue
                if events and events[-1]["state"] == "started":
                    events[-1].update(state="interrupted", known_s=None)
                if any(e["state"] in ("complete", "recovered") for e in events):
                    raise ValueError("completed panel missing")
                event = dict(draw=j, state="started")
                journal["events"].append(event)
                save(index, journal)
                start = time.monotonic()
                try:
                    panel = clock.repeat(
                        lock, case, recount.SOURCE["calibration"], bound["rebuilds"]
                    )
                    check_panel(panel, case, full=True)
                    pack(
                        path,
                        dict(panel=panel, digest=digest(panel), cpu_s=time.monotonic() - start),
                    )
                    event.update(state="complete", receipt=file_hash(path))
                except BaseException as exc:
                    event.update(state="failed", error=type(exc).__name__)
                    raise
                finally:
                    event.update(known_s=time.monotonic() - start)
                    save(index, journal)
                print("Reconfirmed", j, p, s, len(panel["offers"]), flush=True)
        save(directory / "complete.json", dict(lock=lock, journal=digest(journal)))


def report(directory=PANELS, *, full=False):
    root, bound, lock, earlier = prepare()
    header = read(directory / "complete.json")
    journal = read(directory / "starts.json")
    if header != {"lock": lock, "journal": digest(journal)} or journal["inputs"] != bound:
        raise ValueError("unbound run")
    complete = {}
    costs = Counter()
    for e in journal["events"]:
        if e["draw"] != len(complete) or e["state"] not in (
            "complete",
            "recovered",
            "interrupted",
            "failed",
        ):
            raise ValueError("invalid checkpoint order")
        if e["state"] in ("complete", "recovered"):
            complete[e["draw"]] = e
        if e["state"] in ("interrupted", "recovered"):
            costs["unknown_host_remainders"] += 1
        if e["state"] == "failed":
            costs["failed_attempts"] += 1
        if e["known_s"] is not None:
            if not math.isfinite(e["known_s"]) or e["known_s"] <= 0:
                raise ValueError("invalid duration")
            costs["known_cpu_s"] += e["known_s"]
    if len(complete) != 15 or {p.name for p in directory.glob("*.gz")} != {
        f"draw-{i:02d}.json.gz" for i in complete
    }:
        raise ValueError("unexpected campaign")
    views = defaultdict(list)
    rows = []
    check = read(f.OUT / "summary.json")
    cutoff = validate.critical()
    fixed = bound["champion"]
    names = []
    with registered(), register():
        for i, (p, s) in enumerate(f.DRAWS):
            new = (p, s) not in earlier
            path = directory / f"draw-{i:02d}.json.gz" if new else earlier[p, s]
            obj = unpack(path)
            panel = obj["panel"]
            if obj["digest"] != digest(panel):
                raise ValueError("changed clock panel")
            if new:
                event = complete[i]
                if (
                    panel["lock"] != lock
                    or panel["builds"] != bound["rebuilds"]
                    or event["receipt"] != file_hash(path)
                    or not 0 < obj["cpu_s"] <= event["known_s"]
                ):
                    raise ValueError("different input or incomplete cost")
            else:
                source = read(OLD / "complete.json")
                if panel["lock"] != source["lock"] or panel["builds"] != source["builds"]:
                    raise ValueError("wrong historical source")
            case = original(root, p, s, fixed)
            check_panel(panel, case, full=full)
            # Rerank ties under this study's declared order without changing raw observations.
            meta = {k: v for k, v in case.items() if k not in ("points", "offers")}
            panel = dict(panel, scenario=dict(panel["scenario"], **meta))
            prefix = "additional" if new else "reused"
            for m, x in panel["scenario"]["points"].items():
                n = len(x["offered"])
                costs[prefix + "_nominations"] += n
                costs[prefix + "_triplets"] += n * 103 * REPS
                fees = math.fsum(panel["series"]["separate"][m]["worker"])
                prior = x["worker"] - x["terminal_build"] - x["terminal_launch"]
                costs[prefix + "_worker_s"] += fees - prior * REPS
            for association in ASSOCIATIONS:
                for rule in inputs.RULES:
                    row, success = summary.comparison(panel, association, rule)
                    if row["at_least_95"] != (row["joint"] >= cutoff):
                        raise ValueError("binomial cutoff mismatch")
                    rows.append(dict(row, reused=not new))
                    view = association + "_" + rule
                    views[view].append(success)
            if all(x["joint"] >= cutoff for x in rows[-4:]) and case["was_passed"]:
                names.append(dict(profile=p, seed=s))
            print(p, s, "reused" if not new else "added", flush=True)
    if (
        len(rows) != 92
        or sum(r["was_passed"] for r in rows[::4])
        != check["goals"]["available"]["by_agent"][fixed]["joint"]
    ):
        raise ValueError("inconsistent primary or missing contrast")
    output = {}
    for k, v in views.items():
        counts = [sum(column) for column in zip(*v, strict=True)]
        subset = [r for r in rows if r["clocks"] + "_" + r["reference"] == k]
        output[k] = dict(
            mean_passes=sum(counts) / REPS,
            pass_range=[quantile(counts, q) for q in (0.025, 0.975)],
            cold=sum(r["cold"] for r in subset),
            repeatable=sum(r["at_least_95"] for r in subset),
            maximum=max(r["joint"] for r in subset),
            maximum_lower=max(r["lower"] for r in subset),
        )
    return dict(
        lock=lock,
        baseline=fixed,
        original_passes=sum(r["was_passed"] for r in rows[::4]),
        repeatable_original=names,
        views=output,
        costs=dict(costs),
        new_inference_tokens=0,
        repetitions=REPS,
        threshold=cutoff,
        comparisons=len(rows) * REPS,
        scope="conditional on fixed plans and observed agent",
        gpu_action="keep",
    ), rows


def write(dest, directory=PANELS, *, full=False):
    facts, rows = report(directory, full=full)
    dest.mkdir(parents=True, exist_ok=False)
    save(dest / "summary.json", facts)
    table(dest / "repeats.csv", rows)
    return facts


def verify(*, full=False):
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        path = Path(tmp) / "out"
        facts = write(path, full=full)
        for filename in ("summary.json", "repeats.csv"):
            if (path / filename).read_bytes() != (RESULTS / filename).read_bytes():
                raise ValueError("changed retiming results")
        return facts


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--generate", type=Path, help="new or interrupted directory for the 15 additional panels"
    )
    p.add_argument("--panels", type=Path, default=PANELS)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--out", type=Path)
    p.add_argument("--full", action="store_true", help="also regenerate the individual timings")
    args = p.parse_args()
    if args.generate:
        if args.out:
            p.error("produce new panels and report in separate invocations")
        (ROOT / "scratch").mkdir(exist_ok=True)
        produce(args.generate, resume=args.resume)
    elif args.resume:
        p.error("supply --generate for an interrupted campaign")
    elif args.out:
        print(write(args.out, args.panels, full=args.full))
    elif args.panels != PANELS:
        p.error("choose a separate --out for other panels")
    else:
        print(verify(full=args.full))
