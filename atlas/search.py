"""Budgeted searches. Only the evaluator sees the complete timing table."""

from __future__ import annotations

import statistics as st
from dataclasses import dataclass, field

from .core import SCHEDULES
from .model import request
from .policy import Atlas, Posterior, Prior, arms, distance, select_probes
from .simulator import DESIGN, load_tasks, rng

CAPS = DESIGN["checkpoints"]
ADAPTIVE = ("atlas", "atlas_no_model", "atlas_full", "atlas_sparse", "specs")
PROBING = ("atlas", "atlas_no_model", "atlas_full", "atlas_sparse", "fixed")
PROMPTED = ("minimal", "portfolio", "evolution", "atlas", "atlas_full")


def grid_order(options):
    # Typical prior for coalesced accesses, then more aggressive coarsening.
    preferred = [
        "b128w1p",
        "b128w4s",
        "b256w2s",
        "b64w2s",
        "b256w1p",
        "b128w2s",
        "b64w4s",
        "b256w4s",
        "b128w4p",
        "b128w8s",
        "b64w1p",
        "b256w8s",
    ]
    rank = {key: i for i, key in enumerate(preferred)}
    return sorted(options, key=lambda a: rank.get(a.code, len(rank)))


def probe_plan(prior, mode):
    tasks = load_tasks("probes")
    lookup = {t.id: t for t in tasks}
    grid = [a for t in tasks for a in arms(t)]
    if mode == "fixed":
        plan = [a for a in grid if a.code in ("b128w1p", "b128w4s")]
    else:
        plan = select_probes(prior, grid, DESIGN["probes"])
    if len(plan) != DESIGN["probes"]:
        raise ValueError("probe design size")
    return [(lookup[a.task], a) for a in plan]


def calibrate(scenario, prior, mode):
    labels, events = [], []
    setup = set()
    if mode in PROBING:
        for t, a in probe_plan(prior, mode):
            y, e = scenario.observe(t, a, "probe")
            e["setup_s"] = 0.0
            if t.id not in setup:
                e["setup_s"] = sum(
                    scenario.compile_seconds(t, b, "setup") for b in ("vendor", "compiled")
                )
                setup.add(t.id)
            e["gpu_seconds"] += e["setup_s"]
            events.append(e)
            if y is not None:
                labels.append(y)
    return labels, events


@dataclass
class SearchState:
    options: list
    observed: list = field(default_factory=list)
    failed: set = field(default_factory=set)
    history: list = field(default_factory=list)
    stopped: str | None = None

    @property
    def tried(self):
        return self.failed | {row.arm.id for row in self.observed}

    @property
    def left(self):
        tried = self.tried
        return [a for a in self.options if a.id not in tried]

    @property
    def best(self):
        return max(self.observed, key=lambda y: y.log_gain, default=None)


def gp_pick(left, prior, labels):
    model = Posterior(prior, labels)

    def ucb(a):
        mean, sd = model.predict(a)
        return mean + 1.75 * sd

    return max(left, key=ucb)


def evolve(state, lead, rng_):
    """Two alternating islands. Preserve elites in block x layout niches."""
    cells = {}
    side = len(state.history) % 2
    for index, row in enumerate(state.observed):
        if index % 2 != side and len(state.history) % 4:
            continue
        niche = (row.arm.block, row.arm.striped)
        if niche not in cells or cells[niche].log_gain < row.log_gain:
            cells[niche] = row
    if not cells:
        parent = lead
    else:
        elite = sorted(cells.values(), key=lambda y: -y.log_gain)
        parent = rng_.choice(elite[:2]).arm

    # Mutate one coordinate when possible. Alternate exploration with crossover.
    def score(a):
        changes = sum(
            x != y
            for x, y in zip(
                (a.block, a.width, a.striped), (parent.block, parent.width, parent.striped)
            )
        )
        novel = (a.block, a.striped) not in cells
        return (
            0.6 * (changes == 1)
            + 0.3 * novel
            - 0.13 * distance(a, parent)
            - 0.12 * distance(a, lead)
            + rng_.random() * 0.5
        )

    return max(state.left, key=score)


def pick(mode, state, prior, probes, lead, seed, checkpoint):
    left = state.left
    iteration = len(state.history)
    rand = rng(seed, state.options[0].task, iteration, "search-order")
    if not left:
        return None, "stop", "exhausted"
    if mode in ADAPTIVE:
        decision = Atlas(
            prior, probes, DESIGN["minimum_ratio"], check_layouts=mode != "atlas_sparse"
        ).decide(state.options, state.observed, state.failed)
        if mode == "atlas_full" and decision.arm is None:
            return gp_pick(left, prior, probes + state.observed), "retune", "ignore stopping rule"
        if decision.arm is not None and lead is not None and iteration == 0:
            return lead, "probe", "model tie-break on a novel family"
        return decision.arm, decision.action, decision.reason
    if mode == "forced":
        if iteration:
            return None, "stop", "one source proposal"
        return max(left, key=lambda a: prior(a)[0]), "reuse", "source mode"
    if mode == "fixed":
        model = Posterior(prior, probes)
        return max(left, key=lambda a: model.predict(a)[0]), "retune", "fixed prior"
    if mode == "autotune":
        return grid_order(left)[0], "retune", "ordered grid"
    if mode == "scratch":
        return rand.choice(left), "retune", "uniform without replacement"
    if mode == "gp":
        option = gp_pick(left, prior, state.observed) if state.observed else rand.choice(left)
        return option, "retune", "scratch GP-UCB"
    if mode in ("minimal", "portfolio", "evolution"):
        if lead is None:
            raise ValueError("missing lead")
        if (iteration == 0 or (mode != "minimal" and iteration in CAPS)) and lead in left:
            return lead, "retune", "model proposal"
        if mode == "minimal":
            return (
                min(left, key=lambda a: distance(a, lead) + rand.random() * 0.5),
                "retune",
                "local sweep",
            )
        if mode == "evolution":
            return evolve(state, lead, rand), "retune", "island mutation"
        branch = iteration % 4
        if branch == 1:
            return grid_order(left)[0], "retune", "coalescing worker"
        if branch == 2:
            return gp_pick(left, prior, state.observed), "retune", "posterior worker"
        center = state.best.arm if state.best else lead
        if branch == 3:
            return max(left, key=lambda a: distance(a, center)), "retune", "diversity worker"
        return min(left, key=lambda a: distance(a, center)), "retune", "local worker"
    raise ValueError("unknown policy")


def family_lead(engine, device, mode, op, states, prior, probes, stage, previous):
    """Feedback pools only the current family's discovery data at earlier caps."""
    if mode not in PROMPTED:
        return None, None
    if mode in ("atlas", "atlas_full"):
        if stage or op in ("gemm", "axpby", "bias_relu"):
            return previous, None
        if all(Atlas(prior, probes).decide(s.options).arm is None for s in states):
            return None, None
        post = Posterior(prior, probes)
        scores = {
            code: st.fmean(post.predict(a)[0] for s in states for a in s.options if a.code == code)
            for code in SCHEDULES
        }
        shortlist = sorted(scores, key=scores.get, reverse=True)[:4]
        query = request(device, op, "atlas", shortlist=shortlist)
    elif mode == "minimal" and stage:
        return previous, None
    else:
        outcomes = {}
        for s in states:
            for hist in s.history:
                outcomes.setdefault(hist["code"], []).append(hist.get("gain", 0.0))
        table = [(code, st.median(values)) for code, values in outcomes.items()]
        best = sorted(table, key=lambda p: -p[1])[:4]
        # The first lead is unconstrained. Subsequent rounds explore schedules
        # not yet tried on every shape of this family.
        remaining = [key for key in SCHEDULES if len(outcomes.get(key, [])) < len(states)]
        query = request(device, op, mode, best, remaining if stage else [])
    code, record = engine.ask(query)
    return code, dict(
        key=record["key"],
        lead=code,
        tokens=record["usage"]["total"],
        elapsed_s=record["elapsed_s"],
        checkpoint=CAPS[stage],
    )


def run_family(scenario, mode, tasks, prior, probes, engine, seed):
    """Produce a complete trace. Proposals do not receive gate or score labels."""
    states = [SearchState(arms(t)) for t in tasks]
    lead = None
    calls = []
    reports = []
    # A separate baseline setup is charged for every task and each independent policy.
    preparation = {
        t.id: sum(scenario.compile_seconds(t, base, "setup") for base in ("vendor", "compiled"))
        for t in tasks
    }
    charged = dict(preparation)
    confirmations = {t.id: [] for t in tasks}
    for stage, cap in enumerate(CAPS):
        lead, call = family_lead(
            engine, scenario.name, mode, tasks[0].op, states, prior, probes, stage, lead
        )
        if call:
            calls.append(call)
        if sum(c["tokens"] for c in calls) > DESIGN["simulation"]["token_caps_per_family"][stage]:
            raise ValueError("over token budget")
        for t, state in zip(tasks, states):
            root = next((a for a in state.options if a.code == lead), None)
            # Six seconds for two final builds plus one second for timing.
            limit = DESIGN["simulation"]["gpu_seconds_per_task_caps"][stage]
            while len(state.history) < cap and state.stopped is None:
                if charged[t.id] + 10.1 > limit:
                    break
                a, action, reason = pick(mode, state, prior, probes, root, seed, cap)
                if a is None:
                    state.stopped = action + ": " + reason
                    break
                if a.id in state.tried:
                    raise ValueError("repeated schedule")
                label, event = scenario.observe(t, a)
                event.update(
                    action=action,
                    reason=reason,
                    round=cap,
                    worker=len(state.history) % 4 if mode == "portfolio" else 0,
                )
                state.history.append(event)
                charged[t.id] += event["gpu_seconds"]
                if label is None:
                    state.failed.add(a.id)
                else:
                    state.observed.append(label)
            best = state.best
            if best and best.log_gain > 0 and not (state.stopped or "").startswith("discard"):
                result = scenario.finalist(t, best.arm, cap)
                result["checkpoint"] = cap
                confirmations[t.id].append(result)
                charged[t.id] += result["gpu_seconds"]
            else:
                result = None
            if charged[t.id] > limit:
                raise ValueError("over worker budget")
            accepted = bool(result and result["accepted"])
            reports.append(
                dict(
                    task=t.id,
                    op=t.op,
                    category=t.category,
                    split=t.split,
                    checkpoint=cap,
                    attempts=len(state.history),
                    failures=len(state.failed),
                    gpu_seconds=charged[t.id],
                    stopped=state.stopped,
                    accepted=accepted,
                    discovery_pick=best.arm.code if best else None,
                    offered=best.arm.code if result else None,
                    winner=best.arm.code if accepted else "incumbent",
                    speed=result["speed"] if accepted else 1.0,
                )
            )
    return dict(
        op=tasks[0].op,
        mode=mode,
        preparation=preparation,
        requests=calls,
        tasks=[
            dict(task=t.id, history=s.history, confirmations=confirmations[t.id])
            for t, s in zip(tasks, states)
        ],
        reports=reports,
    )


def get_prior(sources, device, mode):
    if mode in ("scratch", "autotune", "gp", "minimal", "portfolio", "evolution"):
        return Prior({}, device, "scratch")
    return Prior(sources, device, "source" if mode == "forced" else "specs")
