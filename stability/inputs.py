"""Bind the repeat to the existing 23 draws and to all submitted schedules."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
from collections import Counter

from atlas.core import ROOT, SCHEDULES, atomic, digest, file_hash, read, save
from atlas.freeze import verify
from scripts import recount

HERE = ROOT / "stability"
TRACES = ROOT / "traces/stability"
RESULTS = ROOT / "results/stability"
LOCK = HERE / "lock.json"
PREVIOUS = "35d0fee7ab8accfa19bf163fdeec8b7fd45fac63"
REPS = 2048
ASSOCIATIONS = ("shared", "separate")
RULES = ("fixed", "reselected")
CANDIDATES = {
    "H100": "atlas",
    "RTX 4090": "allocation",
    "B200": "budgeted",
    "RTX PRO 6000": "budgeted",
}
AGENTS = ("minimal", "portfolio", "evolution", "oe_database")
TASKS = tuple(r["id"] for r in recount.TASKS)
POINTS = ROOT / "results/frontiers/points.csv"
MATCHED = ROOT / "results/diagnostics/matched-agents.csv"


def pack(path, data):
    payload = json.dumps(
        data, sort_keys=True, allow_nan=False, separators=(",", ":")
    ).encode()
    atomic(path, gzip.compress(payload, compresslevel=6, mtime=0))


def unpack(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def table(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def expected():
    ada = read(ROOT / "followup/reservation.json")
    challenge = read(ROOT / "challenge/reservation.json")
    for key, seeds in (
        ("H100", recount.CONFIG["scenario_seeds"]),
        ("RTX 4090", ada["seeds"]),
        ("B200", challenge["endpoints"]["B200"]["seeds"]),
        ("RTX PRO 6000", challenge["endpoints"]["RTXPRO6000SE"]["seeds"]),
    ):
        for seed in seeds:
            yield key, seed


def scenarios():
    """Return the original table order, including the original control order."""
    rows = table(MATCHED)
    pool = table(POINTS)
    frame = {}
    for row in rows:
        name, seed, cap = row["profile"], int(row["seed"]), int(row["selected_cap"])
        choice = CANDIDATES[name]
        available = [
            r
            for r in pool
            if r["profile"] == name
            and int(r["seed"]) == seed
            and int(r["cap"]) == cap
            and r["archive"] == "available"
            and r["policy"] in (*AGENTS, choice)
        ]
        rivals = [r for r in available if r["policy"] != choice]
        others = [r["policy"] for r in rivals]
        need = (
            AGENTS[:-1]
            if name == "H100" and seed != recount.CONFIG["target_seed"]
            else AGENTS
        )
        if (
            sorted(others) != sorted(need)
            or len(available) != 1 + len(need)
            or row["selected"] != choice
            or row["reference"] not in need
            or [r["policy"] for r in available if r["chosen"] == "True"] != [choice]
            or int(row["reference_cap"]) != cap
            or row["policy_as_run"] != "True"
            or cap != (8 if name in ("H100", "RTX 4090") else 16)
            or (name, seed) in frame
        ):
            raise ValueError("unexpected scenario or control pool")
        frame[name, seed] = {
            "profile": name,
            "seed": seed,
            "cap": cap,
            "choice": choice,
            "agents": others,
            "fixed": row["reference"],
            "was_passed": row["joint"] == "True",
            "prices": {r["policy"]: r for r in available},
        }
    if (
        len(frame) != 23
        or set(frame) != set(expected())
        or sum(r["was_passed"] for r in frame.values()) != 3
    ):
        raise ValueError("changed comparison cohort")
    return list(frame.values())


def data_paths():
    files = {
        POINTS,
        MATCHED,
        ROOT / "protocols/freeze.json",
        ROOT / "followup/reservation.json",
        ROOT / "challenge/reservation.json",
        ROOT / "scripts/recount.py",
        ROOT / "scripts/ptx.py",
    }
    for case in scenarios():
        for name in case["prices"]:
            folder, path, _ = recount.path_for(case["profile"], case["seed"], name)
            files.add(path)
            blob = unpack(path)
            for fam in blob.get("run", blob)["families"]:
                for call in fam["requests"]:
                    if len(call["key"]) != 64 or any(
                        k not in "0123456789abcdef" for k in call["key"]
                    ):
                        raise ValueError("invalid receipt")
                    files.add(folder / "receipts" / (call["key"] + ".json"))
    return files


def binding():
    files = data_paths() | {
        HERE / "design.md",
        *(
            HERE / name
            for name in (
                "inputs.py",
                "rebuild.py",
                "clock.py",
                "law.py",
                "summary.py",
                "validate.py",
            )
        ),
    }
    study = {
        "parent": PREVIOUS,
        "original": verify()["root"],
        "draws": 23,
        "repetitions": REPS,
        "associations": list(ASSOCIATIONS),
        "rules": list(RULES),
        "price": "replace final timing only",
        "files": {str(p.relative_to(ROOT)): file_hash(p) for p in sorted(files)},
    }
    return {"inputs": study, "root": digest(study)}


def check():
    a = read(LOCK)
    if a != binding():
        raise ValueError("changed locked input")
    return a["root"]


def offer_key(task, code):
    if task not in TASKS or code not in SCHEDULES:
        raise ValueError("unknown task or program")
    return task + "/" + code


def checked_case(case):
    """Recount from original gate, discovery and inference receipts."""
    profile, seed, cap = case["profile"], case["seed"], case["cap"]
    points = {}
    offers = {}
    for method, price in case["prices"].items():
        _, path, dev = recount.path_for(profile, seed, method)
        saved = unpack(path)
        run = saved.get("run", saved)
        old = recount.raw_points(profile, seed, method)[cap]
        for key in (
            "speed",
            "gpu_seconds",
            "tokens",
            "admissions",
            "attempts",
            "failures",
        ):
            recount.close(float(price[key]), old[key], "price or quality changed")
        if method in case["agents"] and (old["tokens"] <= 0 or old["setup"] != 0):
            raise ValueError("unmetered reference")
        submitted = {}
        last_time = []
        builds = []
        mask = 0
        for f in run["families"]:
            for task in f["tasks"]:
                for e in task["confirmations"]:
                    if e["checkpoint"] != cap:
                        continue
                    t, code = e["task"], e["code"]
                    if t in submitted:
                        raise ValueError("duplicate submission")
                    k = offer_key(t, code)
                    submitted[t] = code
                    if e["accepted"]:
                        mask |= 1 << TASKS.index(t)
                    ident = digest(e)
                    prev = offers.setdefault(
                        k, {"owners": [], "digest": ident, "original": e}
                    )
                    if prev["digest"] != ident:
                        raise ValueError("inconsistent evidence for identical code")
                    prev["owners"].append(method)
                    for b in e["checks"]:
                        last_time.append(recount.series(b["timing_us"], 31))
                        builds.append(b["compile_s"])
                    last_time.append(recount.series(e["score_us"], 41))
        runtime = math.fsum(last_time)
        if (
            len(submitted) != old["gates"]
            or mask.bit_count() != old["admissions"]
            or old["gpu_seconds"] <= runtime + math.fsum(builds)
        ):
            raise ValueError("wrong prefix")
        points[method] = {
            "worker": old["gpu_seconds"],
            "source": old["setup"],
            "tokens": old["tokens"],
            "attempts": old["attempts"],
            "failures": old["failures"],
            "terminal_launch": runtime,
            "terminal_build": math.fsum(builds),
            "speed": old["speed"],
            "mask": mask,
            "offered": submitted,
        }

    def rank(name):
        v = points[name]
        return (v["speed"], v["mask"].bit_count(), -v["worker"])

    b = max(case["agents"], key=rank)
    a = points[case["choice"]]
    original = points[b]
    passed = (
        a["speed"] >= original["speed"]
        and a["mask"].bit_count() >= original["mask"].bit_count()
        and 2 * a["worker"] <= original["worker"]
        and 2 * a["tokens"] <= original["tokens"]
    )
    if case["fixed"] != b or case["was_passed"] != passed:
        raise ValueError("different original decision")
    for r in offers.values():
        r["owners"].sort()
    meta = {k: v for k, v in case.items() if k != "prices"}
    return dict(meta, device=dev, points=points, offers=offers)


def jobsets():
    """Only the list of issued programs is needed by the functional rebuild."""
    runs = {8: set(), 16: set()}
    counted = Counter()
    for case in scenarios():
        for name in case["prices"]:
            _, path, _ = recount.path_for(case["profile"], case["seed"], name)
            obj = unpack(path)
            run = obj.get("run", obj)
            for family in run["families"]:
                for task in family["tasks"]:
                    for q in task["confirmations"]:
                        if q["checkpoint"] == case["cap"]:
                            offer_key(q["task"], q["code"])
                            runs[case["cap"]].add((q["task"], q["code"]))
                            counted[q["accepted"]] += 1
    if counted != Counter({True: 561, False: 392}) or [
        len(runs[k]) for k in (8, 16)
    ] != [105, 62]:
        raise ValueError("partial nomination set")
    return {c: sorted(s) for c, s in runs.items()}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seal", action="store_true")
    p.add_argument("--check-histories", action="store_true")
    args = p.parse_args()
    if args.check_histories:
        audited = [checked_case(c) for c in scenarios()]
        print(
            "Verified original points",
            sum(len(c["points"]) for c in audited),
            "programs",
            sum(len(c["offers"]) for c in audited),
        )
    if args.seal:
        if LOCK.exists() or TRACES.exists() or RESULTS.exists():
            raise ValueError("refusing to relock or overwrite")
        lock = binding()
        save(LOCK, lock)
    if LOCK.exists():
        print(check())
    print("Task-program pairs", {k: len(v) for k, v in jobsets().items()})
