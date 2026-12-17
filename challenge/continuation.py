"""Extend the exact local prefix after search to measure the price of stopping."""

from __future__ import annotations

import math

from atlas.archive import load_panel
from atlas.core import OPS
from atlas.experiment import SOURCE, flatten
from atlas.metrics import suite
from atlas.policy import Label, Prior, arms
from atlas.search import gp_pick
from atlas.simulator import load_tasks, source_labels

from .chooser import OFFER, paired_score


def evaluate(run, sc):
    # Discovery observations and the source alone enter the continuation.
    # Use no anchored calibration and no speed-gate feedback for the added trials.
    cap = 16
    prior = Prior(source_labels(load_panel(SOURCE)), sc.device)
    tasks = load_tasks("test")
    originals = {r["task"]: r for r in flatten(run, cap)}
    traces = {t["task"]: t for f in run["families"] for t in f["tasks"]}
    total = 0.0
    harm = []
    reports = []
    logs = []
    for task in tasks:
        prefix = traces[task.id]["history"]
        candidates = arms(task)
        by_key = {a.code: a for a in candidates}
        first = prefix[0]
        if first["action"] == "reuse":
            gain = sc.prediction_target(task, by_key[first["code"]])
            harm.append(
                dict(
                    task=task.id,
                    code=first["code"],
                    invalid=gain is None,
                    log_gain=gain,
                    harmful=gain is not None and gain < -math.log(1.03),
                )
            )
        tried = {e["code"] for e in prefix}
        if not prefix or len(tried) != len(prefix) or len(tried) > cap:
            raise ValueError("invalid purchased prefix")
        observed = [
            Label(by_key[e["code"]], paired_score(e["timing_us"]))
            for e in prefix
            if not e["failed"]
        ]
        extra = []
        remaining = [a for a in candidates if a.code not in tried]
        while len(prefix) + len(extra) < cap:
            arm = gp_pick(remaining, prior, observed)
            remaining.remove(arm)
            _, e = sc.observe(task, arm)
            total += check_trial(task, arm, e, sc)
            extra.append(e)
            if not e["failed"]:
                observed.append(Label(arm, paired_score(e["timing_us"])))
        candidate = max(observed, key=lambda v: v.log_gain, default=None)
        gate = None
        verified, ratio = False, 1.0
        if candidate and candidate.log_gain > OFFER:
            gate = sc.finalist(task, candidate.arm, cap)
            price, verified, ratio = check_gate(task, candidate.arm.code, gate, sc)
            total += price
        accept = bool(gate and verified)
        reports.append(
            dict(
                task=task.id,
                op=task.op,
                checkpoint=cap,
                offered=gate["code"] if gate else None,
                accepted=accept,
                winner=gate["code"] if accept else "incumbent",
                speed=ratio if accept else 1.0,
            )
        )
        logs.append(dict(task=task.id, extra=extra, confirmation=gate))
    a = suite(list(originals.values()), len(tasks))
    b = suite(reports, len(tasks))
    return dict(
        source="continued discovery after the final decision",
        reuses=harm,
        logs=logs,
        families=[dict(op=f, reports=[r for r in reports if r["op"] == f]) for f in OPS],
        summary=dict(
            first_reuses=len(harm),
            invalid=sum(r["invalid"] for r in harm),
            harmful=sum(r["harmful"] for r in harm),
            audit_worker_s=total,
            tokens=0,
            extra_attempts=sum(len(r["extra"]) for r in logs),
            extra_failures=sum(e["failed"] for r in logs for e in r["extra"]),
            newly_accepted=sum(
                r["accepted"] and not originals[r["task"]]["accepted"] for r in reports
            ),
            lost=sum(not r["accepted"] and originals[r["task"]]["accepted"] for r in reports),
            relative_speed=b["speed"] / a["speed"],
            primary=a,
            continued=b,
        ),
    )


def check_gate(task, code, result, sc, cap=16):
    import statistics as st

    from atlas.checks import equivalent
    from atlas.metrics import compare, numeric, positive
    from atlas.simulator import DESIGN

    if (
        result["kind"] != "confirmation"
        or result["task"] != task.id
        or result["code"] != code
        or len(result["checks"]) != 2
        or not numeric(result["gpu_seconds"])
        or result["gpu_seconds"] <= 0
    ):
        raise ValueError("invalid continuation gate")

    def timings(samples, count):
        if set(samples) != {"generated", "vendor", "compiled"} or any(
            len(positive(v)) != count for v in samples.values()
        ):
            raise ValueError("missing continuation timings")
        return 1e-6 * sum(map(sum, samples.values()))

    fee = 0.0
    accepted = True
    alpha = DESIGN["familywise_alpha_per_task_policy"] / (2 * len(DESIGN["checkpoints"]))
    for idx, gate in enumerate(result["checks"], 1):
        compile_s = sc.compile_seconds(task, code, f"gate-{cap}-{idx}")
        equivalent(compile_s, gate["compile_s"])
        fee += compile_s + timings(gate["timing_us"], DESIGN["gate_pairs_per_build"])
        test = compare(
            gate["timing_us"], margin=DESIGN["minimum_ratio"], alpha=alpha, require_vendor=True
        )
        equivalent(test, gate["comparison"])
        accepted &= test["passes"]
    scores = result["score_us"]
    fee += timings(scores, DESIGN["score_pairs"])
    ratio = min(st.median(scores[k]) for k in ("compiled", "vendor")) / st.median(
        scores["generated"]
    )
    equivalent((fee, accepted, ratio), (result["gpu_seconds"], result["accepted"], result["speed"]))
    return fee, accepted, ratio


def check_trial(task, arm, event, sc):
    from atlas.checks import equivalent
    from atlas.metrics import numeric

    if event["task"] != task.id or event["code"] != arm.code or event["kind"] != "search":
        raise ValueError("different continued discovery")
    fee = sc.compile_seconds(task, arm.code, "search")
    equivalent(fee, event["compile_s"])
    equivalent(sc.invalid(task, arm.code), event["failed"])
    if not event["failed"]:
        paired_score(event["timing_us"])
        fee += 1.0e-6 * sum(map(sum, event["timing_us"].values()))
    if not numeric(fee) or fee <= 0:
        raise ValueError("invalid continuation charge")
    equivalent(fee, event["gpu_seconds"])
    return fee
