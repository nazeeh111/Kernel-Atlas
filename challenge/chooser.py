"""Spend a pooled discovery budget on real target tasks in order of expected gain.

This optimizer receives descriptors, source observations, and a function that buys
one local measurement. It cannot nominate a program it has never measured. No
admission block or scoring observation enters propose().
"""

from __future__ import annotations

import math
import statistics as st
from collections import defaultdict
from dataclasses import dataclass
from typing import Callable

from atlas.core import SCHEDULES, Task
from atlas.metrics import numeric, positive
from atlas.policy import Arm, Label, Posterior, Prior, arms
from followup.allocation import acquisition

CAPS = (4, 8, 16)
MARGIN = math.log(1.05)
OFFER = math.log(1.02)
CUT = 0.00025


@dataclass(frozen=True)
class Plan:
    target_s: float
    rank_weight: float

    def __post_init__(self):
        if not numeric(self.target_s) or self.target_s <= 0:
            raise ValueError("invalid planning allowance")
        if not numeric(self.rank_weight) or not 0 <= self.rank_weight <= 1:
            raise ValueError("invalid source penalty")


@dataclass(frozen=True)
class Observation:
    arm_id: str
    duration_s: float
    log_ratio: float | None

    def __post_init__(self):
        if not numeric(self.duration_s) or self.duration_s <= 0:
            raise ValueError("all purchases require a positive time charge")
        if self.log_ratio is not None and not numeric(self.log_ratio):
            raise ValueError("non-finite gain")


def paired_score(samples):
    """Estimate log gain from matched timings, retaining the faster reference."""
    if set(samples) != {"compiled", "vendor", "generated"}:
        raise ValueError("all references required")
    for v in samples.values():
        if len(positive(v)) != 7:
            raise ValueError("expected seven discovery triplets")
    return min(
        st.fmean(
            math.log(t) - math.log(g) for t, g in zip(samples[k], samples["generated"], strict=True)
        )
        for k in ("vendor", "compiled")
    )


def regrets(prior):
    """Typical within-source log loss relative to the best on the same shape."""
    dist = defaultdict(list)
    for rows in prior.sources.values():
        tasks = defaultdict(dict)
        for r in rows:
            if r.arm.code in tasks[r.arm.task]:
                raise ValueError("duplicate source observation")
            tasks[r.arm.task][r.arm.code] = r
        for block in tasks.values():
            best = max(v.log_gain for v in block.values())
            for code, v in block.items():
                loss = min(0.50, best - v.log_gain)
                dist[(v.arm.family, code)].append(loss)
                dist[(v.arm.group, code)].append(loss)
    return {k: st.median(v) for k, v in dist.items()}


def propose(
    tasks: list[Task],
    prior: Prior,
    plan: Plan,
    buy: Callable[[Task, Arm], Observation],
    *,
    setup_s: float,
    mean_build_s: float,
    caps=CAPS,
):
    """Generate an ordered prefix of the policy. A callback cannot promote code.

    The allowance is a planning target. Setup and purchased discovery charges
    are known. Confirmation cost is projected from the frozen source archive,
    never read from a live admission test. Realized charges are reported later.
    """
    tasks = list(tasks)
    if not tasks or len(tasks) != len({t.id for t in tasks}):
        raise ValueError("expected a nonempty suite with distinct tasks")
    if tuple(caps) not in (CAPS[:1], CAPS[:2], CAPS) or not caps:
        raise ValueError("expected a checkpoint prefix")
    if not all(numeric(v) and v > 0 for v in (setup_s, mean_build_s)):
        raise ValueError("unpriced preparation")
    trial_cost = mean_build_s
    price = setup_s
    gaps = regrets(prior)
    seen = {t.id: set() for t in tasks}
    variants = {t.id: arms(t) for t in tasks}
    pairs = defaultdict(list)
    best = {}
    cache = {}
    path = []
    stages = []

    def option(task):
        if task.id in cache:
            return cache[task.id]
        model = Posterior(prior, pairs[task.op])
        leading = best[task.id].log_gain if task.id in best else -math.inf

        def value(arm):
            mu, sigma = model.predict(arm)
            s = SCHEDULES[arm.code]
            penalty = gaps.get((task.op, arm.code), gaps.get((task.category, arm.code), 0.0))
            adjusted = mu - plan.rank_weight * penalty
            if not s.striped:
                adjusted -= 0.08 * math.log2(s.width)
            gain = acquisition(adjusted, sigma, leading, MARGIN)
            return gain, arm, mu, sigma, penalty, adjusted

        ranked = [value(a) for a in variants[task.id] if a.code not in seen[task.id]]
        cache[task.id] = max(ranked, key=lambda item: (item[0], item[-1]))
        return cache[task.id]

    def purchase(task, cap):
        nonlocal price
        score, arm, mu, sigma, penalty, adjusted = option(task)
        if arm.code in seen[task.id] or len(seen[task.id]) >= cap:
            raise ValueError("overlapping or excessive trials")
        good_elsewhere = any(
            r.arm.code == arm.code and r.log_gain >= MARGIN and r.arm.task != task.id
            for r in pairs[task.op]
        )
        action = "retune" if seen[task.id] else ("reuse" if good_elsewhere else "probe")
        reply = buy(task, arm)
        if not isinstance(reply, Observation) or reply.arm_id != arm.id:
            raise ValueError("changed request identity")
        price += reply.duration_s
        seen[task.id].add(arm.code)
        path.append(
            dict(
                task=task.id,
                code=arm.code,
                action=action,
                checkpoint=cap,
                mu=mu,
                sd=sigma,
                utility=score,
                penalty=penalty,
                adjusted=adjusted,
                estimate=reply.log_ratio,
                worker_s=reply.duration_s,
            )
        )
        if reply.log_ratio is None:
            cache.pop(task.id, None)
        else:
            result = Label(arm, reply.log_ratio)
            pairs[task.op].append(result)
            if task.id not in best or best[task.id].log_gain < result.log_gain:
                best[task.id] = result
            for other in tasks:
                if other.op == task.op:
                    cache.pop(other.id, None)

    def offers():
        return {
            t.id: best[t.id].arm.code if t.id in best and best[t.id].log_gain > OFFER else None
            for t in tasks
        }

    # Every task gets a chance to contradict the archive. The largest shapes
    # in a family usually convey the most information about steady-state work.
    for t in sorted(tasks, key=lambda t: -t.rows * t.cols):
        purchase(t, CAPS[0])
    initial = price
    prior_offers = 0
    for k, cap in enumerate(caps):
        fraction = (0.36, 0.68, 1.0)[k]

        def predicted():
            present = sum(c is not None for c in offers().values())
            return (prior_offers + (len(CAPS) - k) * present) * 2 * trial_cost

        reason = "all task caps reached"
        while True:
            room = max(0.0, plan.target_s - initial - predicted())
            if price + trial_cost > initial + fraction * room:
                reason = "reserved confirmation cost"
                break
            available = [t for t in tasks if len(seen[t.id]) < cap]
            if not available:
                break
            t = max(available, key=lambda t: option(t)[0])
            if option(t)[0] < CUT:
                reason = "low expected improvement"
                break
            purchase(t, cap)
        nominated = offers()
        stages.append(
            dict(
                checkpoint=cap,
                spent=len(path),
                offers=nominated,
                known_s=price,
                projected_proof_s=predicted(),
                stopped=reason,
            )
        )
        prior_offers += sum(c is not None for c in nominated.values())
    return dict(path=path, checkpoints=stages, deployment="keep")
