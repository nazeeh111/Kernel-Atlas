"""Read the raw study without importing any optimizer, simulator or reporting code.

Recompute all published decision inequalities from the actual timing vectors,
logical inference receipts and per-trial prices. The audit observes simulated
times. A successful readback cannot promote a program to a GPU.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import random
import re
import statistics as st
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRACES = ROOT / "traces"
CAPS = (4, 8, 16)
REFS = ("vendor", "compiled")
SUPPLEMENT = ("kt_mls", "oe_database")


def read(path):
    if path.suffix == ".gz":
        with gzip.open(path, "rt") as f:
            return json.load(f)
    return json.loads(path.read_text())


CONFIG = read(ROOT / "protocols/design.json")
TASKS = read(ROOT / "protocols/split.json")["test"]
SOURCE = read(TRACES / "source.json.gz")
COSTS = SOURCE["calibration"]["compile_s"]


def identifier(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    ).hexdigest()


def require(condition, what):
    if not condition:
        raise ValueError(what)


def close(x, y, key):
    require(
        type(x) in (int, float)
        and type(y) in (int, float)
        and math.isfinite(x)
        and math.isfinite(y)
        and math.isclose(x, y, rel_tol=2e-12, abs_tol=1e-12),
        key,
    )


def compile_price(device, seed, task, code, stage):
    key = identifier([seed, device, task, code, stage])
    sample = random.Random(int(key[:16], 16)).choice(COSTS)
    return min(3.0, max(0.05, sample))


def order_index(n):
    # Largest one-based rank k with P[Bin(n,.5)<k] <= 0.05 / (3 x 2 x 2).
    return (
        max(k for k in range(1, n + 1) if sum(math.comb(n, j) for j in range(k)) * 240 <= 2**n) - 1
    )


RANK = order_index(31)


def series(raw, n):
    require(set(raw) == {"compiled", "vendor", "generated"}, "missing reference")
    for values in raw.values():
        require(
            len(values) == n
            and all(type(t) in (int, float) and math.isfinite(t) and t > 0 for t in values),
            "missing or invalid time",
        )
    return math.fsum(x for v in raw.values() for x in v) * 1e-6


def discovery(event, device, seed, kind):
    require(event["kind"] == kind and type(event["failed"]) is bool, "invalid attempt")
    price = compile_price(device, seed, event["task"], event["code"], kind)
    close(event["compile_s"], price, "changed compilation charge")
    if not event["failed"]:
        price += series(event["timing_us"], 7)
    else:
        require("timing_us" not in event, "failed job has samples")
    if kind == "probe":
        price += event["setup_s"]
    close(event["gpu_seconds"], price, "incorrect trial bill")
    return price


def gate(record, device, seed):
    require(len(record["checks"]) == 2 and record["kind"] == "confirmation", "incomplete gate")
    verdict = True
    costs = []
    for i, build in enumerate(record["checks"], 1):
        key = f"gate-{record['checkpoint']}-{i}"
        price = compile_price(device, seed, record["task"], record["code"], key)
        close(price, build["compile_s"], "changed confirmation charge")
        timings = build["timing_us"]
        costs.append(price + series(timings, 31))
        for source in REFS:
            ratios = sorted(
                t / g for t, g in zip(timings[source], timings["generated"], strict=True)
            )
            lower = ratios[RANK]
            close(lower, build["comparison"]["comparisons"][source]["lower"], "wrong lower bound")
            verdict &= lower >= 1.03
    raw = record["score_us"]
    costs.append(series(raw, 41))
    value = min(st.median(raw[r]) for r in REFS) / st.median(raw["generated"])
    require(
        record["accepted"] is verdict and record["speed"] == value, "wrong gate or unrounded score"
    )
    close(record["gpu_seconds"], math.fsum(costs), "wrong confirmation fee")
    return verdict, value, math.fsum(costs)


@lru_cache(maxsize=1)
def source_price():
    tasks = set()
    prices = []
    for e in SOURCE["rows"]:
        d = e["device"]
        k = (d, e["task"])
        if k not in tasks:
            prices.extend(compile_price(d, CONFIG["seed"], e["task"], ref, "setup") for ref in REFS)
            tasks.add(k)
        prices.append(discovery(e, d, CONFIG["seed"], "source"))
    require(len(tasks) == 48 and len(prices) == 1008 + 96, "wrong archive cardinality")
    return math.fsum(prices)


def tokens(path, device, op, call):
    key = call["key"]
    require(re.fullmatch("[a-f0-9]{64}", key), "unknown receipt")
    r = read(path / "receipts" / (key + ".json"))
    require(
        r["key"] == identifier(r["query"]) == key
        and r["query"]["device"] == device
        and r["query"]["operator"] == op
        and r["status"] == "ok"
        and r["returncode"] == 0,
        "unbound model bill",
    )

    def meter(tag):
        m = re.findall(
            r"common_perf_print:\s+" + tag + r" time\s*=\s*[.0-9]+ ms /\s*(\d+) tokens",
            r["meter_log"],
        )
        require(len(m) == 1, "ambiguous meter")
        return int(m[0])

    n = meter("samplers")
    prompt = meter("prompt eval")
    require(
        0 < n - prompt <= 3
        and prompt > 0
        and n == call["tokens"] == r["usage"]["total"]
        and r["usage"]["input"] == prompt
        and r["usage"]["output_including_eos"] == n - prompt
        and r["usage"]["reasoning"] == 0,
        "unbilled model work",
    )
    return n


def path_for(profile, seed, method):
    if profile == "H100":
        if seed == CONFIG["target_seed"]:
            parent = TRACES / ("supplement" if method in SUPPLEMENT else "test")
            return parent, parent / (method + ".json.gz"), profile
        parent = TRACES / "adaptive"
        return parent, parent / str(seed) / (method + ".json.gz"), profile
    if profile == "RTX 4090":
        parent = TRACES / "ada"
        return parent, parent / str(seed) / (method + ".json.gz"), "RTX4090"
    device = {"B200": "B200", "RTX PRO 6000": "RTXPRO6000SE"}[profile]
    parent = TRACES / "challenge"
    return parent, parent / device / str(seed) / (method + ".json.gz"), device


def raw_points(profile, seed, method):
    parent, path, device = path_for(profile, seed, method)
    obj = read(path)
    run = obj.get("run", obj)
    require(
        (run["device"], run["seed"], run["policy"]) == (device, seed, method), "episode mismatch"
    )
    if "run" in obj:
        require(identifier(run) == obj["digest"], "episode hash mismatch")
    paid = set()
    initial = []
    for event in run["probes"]:
        task = event["task"]
        charge = (
            0.0
            if task in paid
            else sum(compile_price(device, seed, task, b, "setup") for b in REFS)
        )
        close(charge, event["setup_s"], "unpriced anchor")
        paid.add(task)
        initial.append(discovery(event, device, seed, "probe"))
    seen = set()
    archive = method in (
        "atlas",
        "atlas_full",
        "atlas_no_model",
        "atlas_sparse",
        "fixed",
        "forced",
        "specs",
        "allocation",
        "budgeted",
    )
    setup = source_price() if archive else 0.0
    close(run["source_s"], setup, "wrong startup price")
    result = {
        c: dict(
            speed=[],
            admissions=0,
            attempts=len(initial),
            failures=sum(e["failed"] for e in run["probes"]),
            charges=initial.copy(),
            tokens=0,
            setup=setup,
            gates=0,
        )
        for c in CAPS
    }
    for family in run["families"]:
        for req in family["requests"]:
            count = tokens(parent, device, family["op"], req)
            for c in CAPS:
                if req["checkpoint"] <= c:
                    result[c]["tokens"] += count
        for t in family["tasks"]:
            name = t["task"]
            require(name not in seen, "duplicate task")
            seen.add(name)
            costs = [compile_price(device, seed, name, b, "setup") for b in REFS]
            close(sum(costs), family["preparation"][name], "wrong preparation")
            arms = set()
            success = set()
            require(all(r["round"] in CAPS for r in t["history"]), "incorrect attempt checkpoint")
            require(all(r["checkpoint"] in CAPS for r in t["confirmations"]), "unexpected gate")
            for c in CAPS:
                work = result[c]
                for e in t["history"]:
                    if e["round"] != c:
                        continue
                    require(e["task"] == name and e["code"] not in arms, "duplicate purchase")
                    costs.append(discovery(e, device, seed, "search"))
                    arms.add(e["code"])
                    if not e["failed"]:
                        success.add(e["code"])
                require(len(arms) <= c, "budget exceeded")
                finals = [r for r in t["confirmations"] if r["checkpoint"] == c]
                reports = [
                    r for r in family["reports"] if r["task"] == name and r["checkpoint"] == c
                ]
                require(
                    len(reports) == 1 and len(finals) == int(bool(reports[0]["offered"])),
                    "incomplete nomination",
                )
                row = reports[0]
                accepted = False
                speed = 1.0
                if finals:
                    q = finals[0]
                    require(
                        q["task"] == name and q["code"] == row["offered"] and q["code"] in success,
                        "unmeasured offer",
                    )
                    accepted, score, price = gate(q, device, seed)
                    work["gates"] += 1
                    costs.append(price)
                    if accepted:
                        speed = score
                require(
                    row["accepted"] is accepted
                    and row["speed"] == speed
                    and row["winner"] == (row["offered"] if accepted else "incumbent"),
                    "changed fallback",
                )
                close(row["gpu_seconds"], math.fsum(costs), "dropped trial")
                work["speed"].append(speed)
                work["admissions"] += accepted
                work["charges"].extend(costs)
                work["attempts"] += len(arms)
                work["failures"] += len(arms) - len(success)
    require({t["id"] for t in TASKS} == seen, "different task set")
    for b in result.values():
        b["speed"] = math.exp(math.fsum(math.log(x) for x in b["speed"]) / 24)
        b["gpu_seconds"] = math.fsum(b.pop("charges"))
    return result


def recount(directory):
    def rows(name):
        with (directory / name).open(newline="") as stream:
            return list(csv.DictReader(stream))

    cache = {}
    prices = {}
    checks = set()
    for p in rows("points.csv"):
        profile, seed, policy, cap = p["profile"], int(p["seed"]), p["policy"], int(p["cap"])
        key = profile, seed, policy
        if key not in cache:
            cache[key] = raw_points(*key)
        b = cache[key][cap]
        n = 0 if p["archive"] == "available" else int(p["archive"])
        price = b["gpu_seconds"] + (b["setup"] / n if n else 0)
        close(price, float(p["gpu_seconds"]), "changed worker price")
        require(
            float(p["speed"]) == b["speed"] and float(p["coverage"]) == b["admissions"] / 24,
            "different suite",
        )
        for field in ("admissions", "attempts", "failures", "tokens"):
            require(b[field] == int(p[field]), field + " discrepancy")
        label = profile, seed, p["archive"], policy, cap
        require(label not in prices, "duplicated frontier")
        prices[label] = dict(b, price=price)
    for p in rows("comparisons.csv"):
        group = p["profile"], int(p["seed"]), p["archive"]
        key = (*group, p["reference"], int(p["reference_cap"]))
        require(key not in checks, "duplicate comparison")
        checks.add(key)
        a = prices[(*group, p["selected"], int(p["selected_cap"]))]
        b = prices[key]
        flags = dict(
            speed=a["speed"] >= b["speed"],
            coverage=a["admissions"] >= b["admissions"],
            half_gpu=2 * a["price"] <= b["price"],
            half_tokens=2 * a["tokens"] <= b["tokens"],
        )
        flags["pass"] = all(flags.values())
        require(all(p[k] == str(v) for k, v in flags.items()), "changed strict comparison")
    n = len({r[:2] for r in cache})
    require(
        (n, len(cache)) in {(1, 15), (23, 342)}
        and len(prices) == len(cache) * 15
        and len(checks) == len(prices) - n * 5,
        "incomplete frontier or comparisons",
    )
    return dict(
        draws=n,
        episodes=len(cache),
        points=len(cache) * 3,
        priced_points=len(prices),
        comparisons=len(checks),
        confirmation_blocks=2 * sum(x[c]["gates"] for x in cache.values() for c in CAPS),
        discovery_trials=sum(r[16]["attempts"] for r in cache.values()),
        failed_trials=sum(r[16]["failures"] for r in cache.values()),
        logical_tokens=sum(r[16]["tokens"] for r in cache.values()),
        rank=RANK + 1,
        classification="hardware unchanged",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--reports", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    check = recount(args.reports)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(check, indent=2, sort_keys=True) + "\n")
    print(check)
