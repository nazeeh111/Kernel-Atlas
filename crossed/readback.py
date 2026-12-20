"""Recover quality, first-use and cumulative bills from raw observations.

This module and scripts.recount use only the standard library. No optimizer,
simulator, or study summary function participates in these calculations.
"""

from __future__ import annotations

import math
from collections import Counter

from scripts import recount as raw
from scripts.recount import CAPS, REFS, TASKS, close, require

IDS = {x["id"]: x for x in TASKS}
ARCHIVE = {
    "atlas",
    "atlas_no_model",
    "atlas_sparse",
    "atlas_full",
    "fixed",
    "specs",
    "forced",
    "allocation",
    "budgeted",
}
POOLED = {"allocation", "budgeted"}
FEEDBACK = {"oe_database", "portfolio", "evolution"}


def charge_probes(events, device, seed):
    paid = set()
    charges = []
    for event in events:
        t = event["task"]
        expected = (
            0 if t in paid else sum(raw.compile_price(device, seed, t, b, "setup") for b in REFS)
        )
        close(event["setup_s"], expected, "missing anchor cost")
        paid.add(t)
        charges.append(raw.discovery(event, device, seed, "probe"))
    return math.fsum(charges)


def grade(task, rows, device, seed):
    name = task["task"]
    history = task["history"]
    gates = task["confirmations"]
    require(len({e["code"] for e in history}) == len(history), "repeated purchase")
    require(
        [e["round"] for e in history] == sorted(e["round"] for e in history)
        and all(e["round"] in CAPS and e["task"] == name for e in history),
        "invalid discovery prefix",
    )
    require(all(e["task"] == name and e["checkpoint"] in CAPS for e in gates), "unexpected gate")
    charges = [raw.compile_price(device, seed, name, b, "setup") for b in REFS]
    valid = set()
    counts = Counter()
    estimates = {}
    for cap in CAPS:
        for trial in history:
            if trial["round"] == cap:
                charges.append(raw.discovery(trial, device, seed, "search"))
                counts["attempts"] += 1
                counts["failed"] += trial["failed"]
                if not trial["failed"]:
                    valid.add(trial["code"])
        require(counts["attempts"] <= cap, "per-task discovery limit exceeded")
        row = rows[name, cap]
        current = [g for g in gates if g["checkpoint"] == cap]
        require(len(current) == int(row["offered"] is not None), "incomplete nomination")
        accepted, score, fee = False, 1.0, 0.0
        if current:
            g = current[0]
            require(g["code"] == row["offered"] and g["code"] in valid, "offer without discovery")
            accepted, ratio, fee = raw.gate(g, device, seed)
            charges.append(fee)
            if accepted:
                score = ratio
        require(
            row["accepted"] is accepted
            and row["speed"] == score
            and row["winner"] == (row["offered"] if accepted else "incumbent"),
            "incorrect decision",
        )
        require(
            all(row[field] == IDS[name][field] for field in ("op", "category", "split")),
            "different workload stratum",
        )
        require(
            row["attempts"] == counts["attempts"] and row["failures"] == counts["failed"],
            "incorrect trial count",
        )
        close(row["gpu_seconds"], math.fsum(charges), "unpaid work")
        estimates[cap] = dict(
            gpu_seconds=math.fsum(charges),
            current_gate=fee,
            accepted=accepted,
            speed=score,
            attempts=counts["attempts"],
            failed=counts["failed"],
            offers=len(current),
        )
    return estimates


def price(run, parent):
    mode, device, seed = run["policy"], run["device"], run["seed"]
    archive = raw.source_price() if mode in ARCHIVE else 0.0
    close(run["source_s"], archive, "archive price mismatch")
    if mode == "budgeted":
        require(not run["probes"], "unexpected off-task probes in the budgeted policy")
    anchors = charge_probes(run["probes"], device, seed)
    nonlocal_calls = []
    paid = {}
    for family in run["families"]:
        op = family["op"]
        tasks = family["tasks"]
        names = [t["task"] for t in tasks]
        require(names == [t["id"] for t in TASKS if t["op"] == op] and names, "wrong family")
        request_keys = set()
        for q in family["requests"]:
            require(
                q["checkpoint"] in CAPS and q["key"] not in request_keys, "ambiguous model request"
            )
            request_keys.add(q["key"])
            nonlocal_calls.append((q["checkpoint"], op, raw.tokens(parent, device, op, q)))
        rows = {(r["task"], r["checkpoint"]): r for r in family["reports"]}
        require(
            len(rows) == len(family["reports"]) == len(CAPS) * len(names), "incomplete decisions"
        )
        require(set(family["preparation"]) == set(names), "preparation mismatch")
        for t in tasks:
            name = t["task"]
            require(name not in paid, "duplicate task")
            close(
                family["preparation"][name],
                sum(raw.compile_price(device, seed, name, b, "setup") for b in REFS),
                "unpriced reference kernels",
            )
            paid[name] = grade(t, rows, device, seed)
    require(list(paid) == list(IDS), "wrong suite order")
    output = {}
    first = TASKS[0]
    for stage, cap in enumerate(CAPS):
        records = [costs[cap] for costs in paid.values()]
        fees = math.fsum([anchors] + [r["gpu_seconds"] for r in records])
        if mode in POOLED:
            # Every measurement in the shared prefix can affect the first decision.
            head = fees - math.fsum(r["current_gate"] for r in records[1:])
        else:
            head = anchors + records[0]["gpu_seconds"]
            if mode in FEEDBACK and stage:
                head += math.fsum(
                    paid[t["id"]][CAPS[stage - 1]]["gpu_seconds"]
                    for t in TASKS[1:]
                    if t["op"] == first["op"]
                )
        requests = [(op, n) for c, op, n in nonlocal_calls if c <= cap]
        result = dict(
            speed=math.exp(math.fsum(math.log(r["speed"]) for r in records) / len(IDS)),
            gpu_seconds=fees,
            source_seconds=archive,
            probe_seconds=anchors,
            first_tokens=sum(n for op, n in requests if op == first["op"]),
            marginal_first_seconds=head,
            cold_first_seconds=head + archive,
            attempts=sum(r["attempts"] for r in records) + len(run["probes"]),
            failed=sum(r["failed"] for r in records) + sum(e["failed"] for e in run["probes"]),
            tokens=sum(n for _, n in requests),
            model_calls=len(requests),
            offers=sum(r["offers"] for r in records),
            accepted=sum(r["accepted"] for r in records),
        )
        output[cap] = result
    return output


def check(estimate, published):
    for k, v in estimate.items():
        if k in (
            "accepted",
            "speed",
            "attempts",
            "failed",
            "model_calls",
            "tokens",
            "first_tokens",
            "offers",
        ):
            require(published[k] == v, "changed " + k)
        else:
            close(published[k], v, "changed " + k)
    require(
        published["coverage"] == estimate["accepted"] / len(IDS), "incorrect admission fraction"
    )
