"""Allocate observations across related shapes using an expected improvement rule.

The policy takes observations, never admission results or score samples.
Observations may come from an external measurement client. A plan has no
authority to replace an implementation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

from atlas.core import SCHEDULES, Task
from atlas.policy import Arm, Label, Posterior, Prior, arms
from atlas.search import SearchState


@dataclass(frozen=True)
class Plan:
    trials: int
    packed_penalty: float
    margin: float = 1.03

    def __post_init__(self):
        if type(self.trials) is not int or not 1 <= self.trials <= 192:
            raise ValueError("invalid suite budget")
        if not (0 <= self.packed_penalty <= 0.25 and 1 <= self.margin <= 2):
            raise ValueError("outside design range")

    def limit(self, cap, size):
        # One observation per task plus a shared pool that increases linearly.
        return min(size * cap, size + (self.trials - size) * (cap - 1) // 7)


def acquisition(mean, sd, best, margin):
    """Expected log-speed improvement plus a reward for first clearing the gate."""
    if sd <= 0 or not math.isfinite(sd + mean):
        raise ValueError("invalid prediction")
    threshold = max(margin, best)
    z = (mean - threshold) / sd
    win = 0.5 * math.erfc(-z / math.sqrt(2.0))
    improvement = sd * math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi) + (mean - threshold) * win
    return max(0.0, improvement) + (0.18 * win if best < margin else 0.0)


def propose(
    tasks: list[Task],
    prior: Prior,
    probes: list[Label],
    plan: Plan,
    measure: Callable[[Task, Arm], Label | None],
    caps=(4, 8, 16),
):
    """Buy discovery results in a globally ordered sequence.

    A caller can use cap prefixes (e.g. (4,8)). Every invocation is logged
    before its result is used. A failed trial consumes its slot. All tasks
    are eligible before the first stopping decision.
    """
    if not tasks or len({t.id for t in tasks}) != len(tasks) or plan.trials < len(tasks):
        raise ValueError("distinct tasks and at least one slot per task required")
    if tuple(caps) not in ((4,), (4, 8), (4, 8, 16)):
        raise ValueError("use an ordered checkpoint prefix")
    if {t.id for t in tasks} & {p.arm.task for p in probes}:
        raise ValueError("query appears in calibration")
    states = {t.id: SearchState(arms(t)) for t in tasks}
    families = list(dict.fromkeys(t.op for t in tasks))
    pool = {op: [] for op in families}
    cache = {}
    path = []
    threshold = math.log(plan.margin)

    def option(t):
        state = states[t.id]
        if t.id in cache:
            return cache[t.id]
        posterior = Posterior(prior, [*probes, *pool[t.op]])
        scores = []
        best = state.best.log_gain if state.best else -math.inf
        for a in state.left:
            mu, sd = posterior.predict(a)
            s = SCHEDULES[a.code]
            if not s.striped and s.width > 1:
                mu -= plan.packed_penalty * math.log2(s.width)
            score = acquisition(mu, sd, best, threshold)
            scores.append((score, mu, sd, a))
        score, mu, sd, arm = max(scores, key=lambda entry: entry[0])
        reuse = any(
            r.arm.code == arm.code and r.arm.task != t.id and r.log_gain >= threshold
            for r in pool[t.op]
        )
        action = "retune" if state.tried else ("reuse" if reuse else "probe")
        cache[t.id] = (score, mu, sd, arm, action)
        return cache[t.id]

    def buy(t, cap):
        score, mu, sd, arm, action = option(t)
        state = states[t.id]
        if arm.id in state.tried:
            raise ValueError("duplicate observation")
        log = dict(
            task=t.id,
            code=arm.code,
            checkpoint=cap,
            action=action,
            mean=mu,
            sigma=sd,
            utility=score,
            prior_count=len(pool[t.op]),
        )
        path.append(log)
        state.history.append(log)
        answer = measure(t, arm)
        if answer is None:
            state.failed.add(arm.id)
            cache.pop(t.id, None)
        else:
            if answer.arm != arm:
                raise ValueError("measurement changed identity")
            state.observed.append(answer)
            pool[t.op].append(answer)
            for related in tasks:
                if related.op == t.op:
                    cache.pop(related.id, None)

    # Start with the largest shape of each family to reduce launch dilution.
    for t in sorted(tasks, key=lambda t: -t.cols * t.rows):
        buy(t, caps[0])
    ends = []
    for cap in caps:
        while len(path) < plan.limit(cap, len(tasks)):
            available = [t for t in tasks if len(states[t.id].history) < cap and states[t.id].left]
            if not available:
                break
            t = max(available, key=lambda t: option(t)[0])
            if option(t)[0] < 0.0005:
                break
            buy(t, cap)
        ends.append(dict(checkpoint=cap, spent=len(path), budget=plan.limit(cap, len(tasks))))
    return dict(path=path, checkpoints=ends, deployment="keep")
