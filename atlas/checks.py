"""Recompute saved decisions. Integrity checking does not authenticate a device."""

from __future__ import annotations

import math
from hashlib import sha256

from .archive import FAMILIES, HUB, PANEL, PROFILES, load_panel
from .core import OPS, ROOT, SCHEDULES, digest, emit, file_hash, read
from .experiment import flatten, operating_points, run_epoch, select_reference
from .freeze import verify
from .host import hidden
from .ir import unit
from .metrics import compare, numeric, positive
from .model import Model, validate
from .simulator import DESIGN, load_tasks


def equivalent(x, y, where="root"):
    """Tolerate round-off only. No missing fields, identities or changed decisions."""
    if isinstance(x, dict) and isinstance(y, dict):
        if set(x) != set(y):
            raise ValueError(f"{where}: field mismatch")
        for k in x:
            equivalent(x[k], y[k], where + "." + str(k))
    elif isinstance(x, (list, tuple)) and isinstance(y, (list, tuple)):
        if len(x) != len(y):
            raise ValueError(f"{where}: length mismatch")
        for i, (left, right) in enumerate(zip(x, y)):
            equivalent(left, right, f"{where}[{i}]")
    elif type(x) is float and type(y) is float:
        if not (
            math.isfinite(x)
            and math.isfinite(y)
            and math.isclose(x, y, rel_tol=1e-10, abs_tol=1e-12)
        ):
            raise ValueError(f"{where}: numeric mismatch")
    elif type(x) is not type(y) or x != y:
        raise ValueError(f"{where}: value mismatch")


def verify_cases(cases, jobs, *, sanitized=False):
    count = 0
    for row, (task, code, seed, pattern, reps) in zip(cases, jobs, strict=True):
        s = SCHEDULES[code]
        identity = ((OPS.index(task.op) * 512 + s.block) * 16 + s.width) * 2 + s.striped
        fingerprint = sha256(emit(task.op, code).encode()).hexdigest()
        expected = dict(
            task=task.id,
            code=code,
            seed=seed,
            pattern=pattern,
            dispatch=identity,
            candidate_sha256=fingerprint,
            cells=task.rows * task.cols,
        )
        if sanitized:
            expected["unique_writes"] = True
        expected.update(fp32=True, guards=True, inputs_intact=True)
        equivalent(expected, {k: row[k] for k in expected})
        if not numeric(row["error_over_bound"]) or not 0 <= row["error_over_bound"] <= 1:
            raise ValueError("failed numerical comparison")
        if not numeric(row["max_abs"]) or row["max_abs"] < 0:
            raise ValueError("invalid reported error")
        if reps:
            for section in ("kernel", "pipeline"):
                block = row["timing_us"][section]
                if any(len(positive(values)) != reps for values in block.values()):
                    raise ValueError("short timing block")
                compare(block)
        count += 1
    if count == 0:
        raise ValueError("no execution evidence")
    return count


def verify_grid():
    total = 0
    for i, op in enumerate(OPS):
        result = read(ROOT / f"traces/grid/{op}.json")
        build = result["build"]
        if (
            result["backend"] != "host-lane"
            or "-fsanitize=address,undefined" not in build["flags"]
            or "-DATLAS_AUDIT" not in build["flags"]
            or build["host_source"] != file_hash(ROOT / "kernels/host.cpp")
            or build["lane_source"] != file_hash(ROOT / "kernels/lane.cuh")
        ):
            raise ValueError("sanitizer or code identity changed")
        jobs = hidden([(op, k) for k in SCHEDULES], 2491 + i)
        total += verify_cases(result["cases"], jobs, sanitized=True)
    return total


def rebuild_jobs(runs, cap):
    tasks = {t.id: t for t in load_tasks("test")}
    pairs = set()
    rows = set()
    for run in runs:
        for r in flatten(run, cap):
            if r["offered"]:
                pairs.add((r["op"], r["offered"]))
                rows.add((r["task"], r["offered"]))
            if r["accepted"] and r["offered"] != r["winner"]:
                raise ValueError("unbound acceptance")
    seed = DESIGN["host_test_seed"] + cap * 100
    return sorted(pairs), [
        (tasks[key], code, seed + 1000 + i, 0, 0) for i, (key, code) in enumerate(sorted(rows))
    ]


def verify_rebuilds(runs, folder):
    records = []
    for cap in DESIGN["checkpoints"]:
        stored = load_panel(folder / f"checkpoint-{cap}.json.gz")
        pairs, extra = rebuild_jobs(runs, cap)
        seed = DESIGN["host_test_seed"] + cap * 100
        request = digest(
            [verify()["root"], "test", cap, pairs, [(t.id, key, s) for t, key, s, _, _ in extra]]
        )
        check = stored["proof"]
        if not (
            stored["request"] == request
            and stored["digest"] == digest(check)
            and stored["pairs"] == [list(p) for p in pairs]
            and check["seed"] == seed
            and check["build"]["kernels"] == len(pairs)
            and check["build"]["unit"] == sha256(unit(pairs).encode()).hexdigest()
            and check["build"]["sdk_shim"] == file_hash(ROOT / "kernels/frontend.h")
            and check["backend"] == "host-adapted CUDA IR"
        ):
            raise ValueError("wrong rebuild or changed evidence")
        if "ptx" in check["build"]:
            if file_hash(folder / f"checkpoint-{cap}.ptx") != check["build"]["ptx"]:
                raise ValueError("PTX changed")
        n = verify_cases(check["cases"], [*hidden(pairs, seed), *extra])
        records.append(
            dict(
                checkpoint=cap,
                schedules=len(pairs),
                checks=n,
                full_size=len(extra),
                peak_error_fraction=max(c["error_over_bound"] for c in check["cases"]),
            )
        )
    return records


def verify_panels(target):
    directory = ROOT / "traces/panels"
    out = []
    for f in FAMILIES:
        domain = load_panel(directory / f"{f}_A100.json.gz")
        devs = PROFILES["source"] + [PROFILES["validation"]]
        if target:
            devs += [PROFILES["target_replay"]]
        for device in devs:
            p = load_panel(directory / f"{f}_{device}.json.gz")
            if (
                p["family"] != f
                or p["device"] != device
                or p["blob"] != HUB["blobs"][device][f]
                or p["keys"] != domain["keys"]
                or len(set(p["keys"])) != PANEL
                or len(p["rows"]) != PANEL
                or p["shape"] != domain["shape"]
                or p["params"] != domain["params"]
            ):
                raise ValueError("panel identity mismatch")
            for key, row in zip(p["keys"], p["rows"]):
                if (
                    f == "hotspot"
                    and key.split(",")[p["params"].index("temporal_tiling_factor")] != "2"
                ):
                    raise ValueError("unequal work")
                if row["status"] == "ok":
                    if len(positive(row["times_ms"])) != 32:
                        raise ValueError("incorrect repetition count")
                elif row["status"] not in ("absent", "failed"):
                    raise ValueError("unknown outcome")
            out.append((f, device))
    return len(out)


def receipt_check(run, folder):
    seen = set()
    for f in run["families"]:
        for event in f["requests"]:
            name = event["key"]
            if (
                not isinstance(name, str)
                or len(name) != 64
                or not all(k in "0123456789abcdef" for k in name)
            ):
                raise ValueError("invalid receipt key")
            receipt = read(folder / (name + ".json"))
            query = receipt["query"]
            code = validate(query, receipt)
            if (
                name in seen
                or name != receipt["key"]
                or event["lead"] != code
                or event["elapsed_s"] != receipt["elapsed_s"]
                or event["tokens"] != receipt["usage"]["total"]
                or query["operator"] != f["op"]
                or query["device"] != run["device"]
                or query["policy"] != ("atlas" if run["policy"] == "atlas_full" else run["policy"])
            ):
                raise ValueError("unbound model proposal")
            seen.add(name)
    return seen


def validate_accounting(run):
    """Reprice all operations from saved meter fields, including failed proposals."""
    for family in run["families"]:
        for task in family["tasks"]:
            name = task["task"]
            spent = family["preparation"][name]
            for cap in DESIGN["checkpoints"]:
                events = [e for e in task["history"] if e["round"] == cap]
                for e in events:
                    fee = e["compile_s"]
                    if not e["failed"]:
                        fees = e["timing_us"]
                        if set(fees) != {"vendor", "compiled", "generated"} or any(
                            len(positive(s)) != DESIGN["search_pairs"] for s in fees.values()
                        ):
                            raise ValueError("incomplete search triplet")
                        fee += 1e-6 * sum(map(sum, fees.values()))
                    equivalent(fee, e["gpu_seconds"])
                    spent += fee
                reports = [
                    r for r in family["reports"] if r["task"] == name and r["checkpoint"] == cap
                ]
                if len(reports) != 1:
                    raise ValueError("missing checkpoint")
                r = reports[0]
                finals = [e for e in task["confirmations"] if e["checkpoint"] == cap]
                if len(finals) != int(bool(r["offered"])):
                    raise ValueError("unbound final")
                for e in finals:
                    if len(e["checks"]) != 2 or e["code"] != r["offered"]:
                        raise ValueError("missing second build")
                    accepted = True
                    fee = 0.0
                    for gate in e["checks"]:
                        tests = gate["timing_us"]
                        if any(len(v) != DESIGN["gate_pairs_per_build"] for v in tests.values()):
                            raise ValueError("incomplete gate")
                        stats = compare(
                            tests,
                            margin=DESIGN["minimum_ratio"],
                            require_vendor=True,
                            alpha=DESIGN["familywise_alpha_per_task_policy"]
                            / (2 * len(DESIGN["checkpoints"])),
                        )
                        equivalent(stats, gate["comparison"])
                        accepted &= stats["passes"]
                        fee += gate["compile_s"] + 1e-6 * sum(map(sum, tests.values()))
                    scores = e["score_us"]
                    import statistics as st

                    if set(scores) != {"compiled", "vendor", "generated"} or any(
                        len(positive(v)) != DESIGN["score_pairs"] for v in scores.values()
                    ):
                        raise ValueError("incomplete scoring block")
                    ratio = min(st.median(scores[k]) for k in ("vendor", "compiled")) / st.median(
                        scores["generated"]
                    )
                    equivalent(ratio, e["speed"])
                    equivalent(ratio if accepted else 1.0, r["speed"])
                    if accepted != e["accepted"] or accepted != r["accepted"]:
                        raise ValueError("changed gate")
                    fee += 1e-6 * sum(map(sum, scores.values()))
                    equivalent(fee, e["gpu_seconds"])
                    spent += fee
                if not r["accepted"] and (r["speed"] != 1.0 or r["winner"] != "incumbent"):
                    raise ValueError("invalid fallback")
                if not finals and r["accepted"]:
                    raise ValueError("acceptance without evidence")
                equivalent(spent, r["gpu_seconds"])
    charged = set()
    for probe in run["probes"]:
        fee = probe["compile_s"] + probe["setup_s"]
        if (probe["setup_s"] > 0) != (probe["task"] not in charged):
            raise ValueError("missing or repeated calibration setup")
        charged.add(probe["task"])
        if not probe["failed"]:
            fee += 1e-6 * sum(map(sum, probe["timing_us"].values()))
        equivalent(fee, probe["gpu_seconds"])


def inspect_phase(phase, *, full=False, work=None):
    if phase == "test":
        verify()
    path = ROOT / "traces" / phase
    device = PROFILES["validation" if phase == "development" else "target_scenario"]
    expected = DESIGN["seed" if phase == "development" else "target_seed"]
    seen = set()
    runs = []
    for mode in DESIGN["comparators"]:
        run = load_panel(path / (mode + ".json.gz"))
        if (run["kind"], run["policy"], run["device"], run["seed"]) != (
            "simulation",
            mode,
            device,
            expected,
        ):
            raise ValueError("wrong phase")
        seen.update(receipt_check(run, path / "receipts"))
        validate_accounting(run)
        if full:
            if not work:
                raise ValueError("a checkpoint directory is required")
            rebuilt = run_epoch(device, mode, Model(path / "receipts"), work, resume=False)
            equivalent(run, rebuilt)
        runs.append(run)
    if seen != {p.stem for p in (path / "receipts").glob("*.json")}:
        raise ValueError("unexpected or missing receipts")
    points = operating_points(runs)
    equivalent(points, read(path / "points.json"))
    if phase == "development":
        equivalent(
            dict(policy=select_reference(points), checkpoint=DESIGN["checkpoints"][-1]),
            read(path / "reference.json"),
        )
    return runs


def validate_host_smoke(record):
    """Bind the recorded choice, two rebuilds and the timed target before payback."""
    import statistics as st

    from .core import Task

    op = "bias_relu"
    source = Task(op, 127, 1025)
    target = Task(op, 383, 1023)
    options = ("b64w1p", "b128w2p", "b128w4s", "b256w8p")
    if (record["source"], record["target"], record["gpu_action"]) != (source.id, target.id, "keep"):
        raise ValueError("wrong host workload or deployment scope")
    verify_cases(record["search"], [(source, k, 2026, 0, 21) for k in options])
    best = min(record["search"], key=lambda r: st.median(r["timing_us"]["kernel"]["generated"]))[
        "code"
    ]
    if record["proposal"] != best:
        raise ValueError("wrong discovery choice")
    n = len(record["final"]["cases"][-1]["timing_us"]["kernel"]["generated"])
    if not 21 <= n <= 1000:
        raise ValueError("incomplete final timing")
    for phase, seed, input_seed, reps in [("audit", 8225, 841, 0), ("final", 94531, 842, n)]:
        cases = record[phase]["cases"]
        verify_cases(
            cases,
            [*hidden([(op, best)], seed), (target, best, input_seed, 0, reps)],
            sanitized=phase == "audit",
        )
    builds = [record["source_build"], record["audit"]["build"], record["final"]["build"]]
    for b in builds:
        if b["host_source"] != file_hash(ROOT / "kernels/host.cpp") or b[
            "lane_source"
        ] != file_hash(ROOT / "kernels/lane.cuh"):
            raise ValueError("changed host source")
    if "-fsanitize=address,undefined" not in builds[1]["flags"]:
        raise ValueError("missing sanitized rebuild")
    for name in ("pipeline", "kernel"):
        if (
            "Accelerate" in builds[-1]["flags"]
            and "accelerate" not in record["final"]["cases"][-1]["timing_us"][name]
        ):
            raise ValueError("missing native CPU comparator")
    total = (
        sum(positive([b["seconds"] for b in builds]))
        + record["search_s"]
        + sum(record[key]["check_seconds"] for key in ("audit", "final"))
    )
    if not numeric(record["wall_seconds"]) or record["wall_seconds"] < total:
        raise ValueError("impossible host cost")
