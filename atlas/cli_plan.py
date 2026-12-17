"""Offline one-task recommendations. No simulated winner crosses into deployment."""

from __future__ import annotations

import math

from .archive import PROFILES, load_panel
from .core import SCHEDULES, Task
from .experiment import SOURCE
from .policy import Atlas, Device, Label, Prior, arms
from .search import SearchState, calibrate
from .simulator import DESIGN, Scenario, load_tasks, source_labels


def plan(task, profile, limit=8, *, simulate=False, measurements=None):
    if not isinstance(task, Task) or type(limit) is not int or not 1 <= limit <= len(SCHEDULES):
        raise ValueError("invalid planning request")
    if not isinstance(profile, Device) or not all(
        type(v) in (int, float) and math.isfinite(v) and v > 0
        for v in (profile.fp32, profile.bandwidth, profile.wave)
    ):
        raise ValueError("invalid device descriptor")
    if simulate and measurements is not None:
        raise ValueError("cannot mix simulated and supplied evidence")
    if simulate and profile.name not in (PROFILES["validation"], PROFILES["target_scenario"]):
        raise ValueError("simulation supports only registered development and test devices")
    if simulate and profile.name == PROFILES["target_scenario"]:
        from .freeze import verify

        verify()
    source = load_panel(SOURCE)
    labels = {d: y for d, y in source_labels(source).items() if d.name != profile.name}
    prior = Prior(labels, profile)
    options = arms(task)
    state = SearchState(options)
    observations = measurements or []
    probes = []
    log = dict(
        task=task.record(),
        device=profile.name,
        origin="simulation" if simulate else "planning",
        source="simulated archive",
        deployment="keep",
        attempts=state.history,
    )
    if simulate:
        if task.id in {t.id for t in load_tasks("probes")}:
            raise ValueError("choose a task outside the calibration set")
        seed = (
            DESIGN["target_seed"] if profile.name == PROFILES["target_scenario"] else DESIGN["seed"]
        )
        scenario = Scenario(profile.name, seed, source["calibration"])
        probes, events = calibrate(scenario, prior, "atlas")
        log.update(probe_count=len(events), probe_seconds=sum(x["gpu_seconds"] for x in events))
    else:
        lookup = {a.id: a for t in load_tasks("probes") for a in arms(t)}
        lookup.update({a.id: a for a in options})
        used = set()
        for event in observations:
            identity = event["task"] + "/" + event["code"]
            if identity in used:
                raise ValueError("duplicate supplied measurement")
            used.add(identity)
            a = lookup[identity]
            ref = event["baseline_us"]
            t = event["candidate_us"]
            if not all(type(x) in (float, int) and math.isfinite(x) and x > 0 for x in (ref, t)):
                raise ValueError("invalid timing")
            row = Label(a, math.log(ref / t))
            if a.task == task.id:
                state.observed.append(row)
                state.history.append(event)
            else:
                probes.append(row)
        log["probe_count"] = len(probes)
    policy = Atlas(prior, probes, DESIGN["minimum_ratio"])
    while len(state.history) < limit:
        choice = policy.decide(options, state.observed, state.failed)
        key = choice.arm.code if choice.arm else None
        log.update(action=choice.action, reason=choice.reason, proposal=key)
        if not choice.arm or not simulate:
            break
        datum, event = scenario.observe(task, choice.arm)
        event.update(action=choice.action, reason=choice.reason)
        state.history.append(event)
        if datum is None:
            state.failed.add(choice.arm.id)
        else:
            state.observed.append(datum)
    else:
        log.update(action="stop", reason="budget", proposal=None)
    if state.best and log["action"] != "discard":
        log["best_observed"] = state.best.arm.code
        if simulate and state.best.log_gain > 0:
            final = scenario.finalist(task, state.best.arm, limit)
            log.update(
                confirmation=final,
                simulated_ratio=final["speed"] if final["accepted"] else 1.0,
                simulated_selection=final["code"] if final["accepted"] else "incumbent",
            )
    if simulate and "confirmation" not in log:
        log.update(simulated_ratio=1.0, simulated_selection="incumbent")
    return log
