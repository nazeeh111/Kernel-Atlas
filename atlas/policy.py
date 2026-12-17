"""Task-conditional empirical prior and a small Gaussian residual model.

Only source labels and explicitly purchased measurements reach this module.
The oracle, validation observations, device simulator and cost model live elsewhere.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import zip_longest

from .core import SCHEDULES


@dataclass(frozen=True)
class Arm:
    task: str
    family: str
    group: str
    code: str
    # Coordinates are comparable across task families, including the replay panel.
    scale: float
    depth: float
    stride: float
    block: float
    width: float
    striped: float
    extra: tuple[float, ...] = ()

    @property
    def id(self):
        return self.task + "/" + self.code


def arms(task):
    return [
        Arm(
            task.id,
            task.op,
            task.category,
            s.code,
            math.log2(task.rows * task.cols),
            math.log2(task.inner),
            math.log2(task.stride),
            math.log2(s.block),
            math.log2(s.width),
            float(s.striped),
        )
        for s in SCHEDULES.values()
    ]


@dataclass(frozen=True)
class Device:
    name: str
    vendor: str
    bandwidth: float  # GB/s
    fp32: float  # TFLOP/s
    wave: int

    def distance(self, other):
        return (
            abs(math.log(self.bandwidth / other.bandwidth)) * 0.35
            + abs(math.log(self.fp32 / other.fp32)) * 0.25
            + abs(math.log2(self.wave / other.wave)) * 0.6
            + 0.85 * (self.vendor != other.vendor)
        )


@dataclass(frozen=True)
class Label:
    arm: Arm
    log_gain: float

    def __post_init__(self):
        if not math.isfinite(self.log_gain):
            raise ValueError("nonfinite label")


def distance(a, b):
    same = a.family == b.family
    return (
        (a.scale - b.scale) ** 2 / 24
        + (a.depth - b.depth) ** 2 / 20
        + (a.stride - b.stride) ** 2 * 0.55
        + (a.block - b.block) ** 2 * 0.6
        + (a.width - b.width) ** 2 * 0.5
        + 0.75 * (a.striped - b.striped) ** 2
        + (
            sum((u - v) ** 2 for u, v in zip_longest(a.extra, b.extra, fillvalue=0.0))
            if same
            else sum(u * u for u in a.extra) + sum(v * v for v in b.extra)
        )
        + 0.7 * (not same)
        + 2.5 * (a.group != b.group)
    )


def covariance(a, b):
    return 0.22**2 * math.exp(-0.5 * distance(a, b)) + (0.12**2 if a.task == b.task else 0)


def solve(matrix, rhs):
    """Gaussian elimination with partial pivoting for the small regularized GP."""
    n = len(rhs)
    a = [list(row) + [v] for row, v in zip(matrix, rhs, strict=True)]
    for j in range(n):
        best = max(range(j, n), key=lambda i: abs(a[i][j]))
        a[j], a[best] = a[best], a[j]
        if abs(a[j][j]) < 1e-14:
            raise ValueError("singular system")
        for i in range(j + 1, n):
            factor = a[i][j] / a[j][j]
            for k in range(j, n + 1):
                a[i][k] -= factor * a[j][k]
    x = [0.0] * n
    for i in reversed(range(n)):
        x[i] = (a[i][-1] - sum(a[i][j] * x[j] for j in range(i + 1, n))) / a[i][i]
    return x


class Prior:
    """Kernel regression on source shapes. Unseen operators borrow at class level."""

    def __init__(self, sources, target, mode="specs"):
        if mode not in ("source", "specs", "scratch"):
            raise ValueError("invalid source mode")
        if any(device.name == target.name for device in sources):
            raise ValueError("target in source archive")
        self.sources = {dev: tuple(rows) for dev, rows in sources.items()}
        self.target, self.mode = target, mode
        self.by_config = {}
        self.cache = {}
        for dev, rows in self.sources.items():
            for r in rows:
                self.by_config.setdefault((dev, r.arm.family, r.arm.code), []).append(r)

    def supports(self, arm):
        """A familiar workload class is required for cross-operator transfer."""
        return any(r.arm.group == arm.group for rows in self.sources.values() for r in rows)

    def __call__(self, arm):
        if arm in self.cache:
            return self.cache[arm]
        if self.mode == "scratch" or not self.sources:
            return 0.0, 0.25
        data = []
        for device, rows in self.sources.items():
            # Prefer the same transformation in the same operator when available.
            choices = self.by_config.get((device, arm.family, arm.code))
            if choices is None:
                choices = [r for r in rows if r.arm.group == arm.group] or rows
            if not choices:
                continue
            matches = [(distance(arm, row.arm), row.log_gain) for row in choices]
            lo = min(d for d, _ in matches)
            kernel = [(math.exp(-1.5 * (d - lo)), max(-2.0, min(2.0, z))) for d, z in matches]
            estimate = sum(w * z for w, z in kernel) / sum(w for w, _ in kernel)
            weight = 1 if self.mode == "source" else math.exp(-1.5 * self.target.distance(device))
            data.append((weight, estimate))
        if not data:
            return 0.0, 0.25
        total = sum(w for w, _ in data)
        mu = sum(w * x for w, x in data) / total
        std = math.sqrt(sum(w * (x - mu) ** 2 for w, x in data) / total)
        self.cache[arm] = mu, min(0.42, std)
        return self.cache[arm]


class Posterior:
    """Update the prior using only the labels already revealed."""

    def __init__(self, prior, seen=()):
        self.prior = prior
        self.seen = tuple(seen)
        self.x = [r.arm for r in self.seen]
        if len({a.id for a in self.x}) != len(self.x):
            raise ValueError("duplicate observation")
        self.matrix = [
            [covariance(a, b) + (0.04**2 if a == b else 0) for b in self.x] for a in self.x
        ]
        residual = [max(-1.0, min(1.0, r.log_gain - prior(r.arm)[0])) for r in self.seen]
        self.alpha = solve(self.matrix, residual)
        # Reuse the factor across all remaining arms instead of refitting the
        # covariance solve for each variance. The diagonal includes observation noise.
        self.lower = []
        for i, row in enumerate(self.matrix):
            block = []
            for j in range(i):
                cross = sum(block[k] * self.lower[j][k] for k in range(j))
                block.append((row[j] - cross) / self.lower[j][j])
            self.lower.append(block + [math.sqrt(row[i] - sum(x * x for x in block))])

    def predict(self, arm):
        mean, spread = self.prior(arm)
        v = [covariance(arm, b) for b in self.x]
        mu = mean + sum(x * y for x, y in zip(v, self.alpha))
        projected = []
        for i, row in enumerate(self.lower):
            projected.append((v[i] - sum(x * y for x, y in zip(row, projected))) / row[-1])
        var = covariance(arm, arm) - sum(x * x for x in projected)
        if var < -1e-10:
            raise ValueError("negative conditional variance")
        return mu, math.sqrt(max(0.0, var) + (0.45 * spread) ** 2)


def select_probes(prior, pool, count):
    """Greedy high-uncertainty design without peeking at target observations."""
    if not 0 <= count <= len(pool):
        raise ValueError("invalid probe budget")
    chosen = []
    remaining = list(pool)
    for _ in range(count):
        model = Posterior(prior, [Label(p, prior(p)[0]) for p in chosen])

        def score(a):
            spread = prior(a)[1]
            return (
                model.predict(a)[1] + 0.25 * spread - 0.06 * sum(a.group == p.group for p in chosen)
            )

        pick = max(remaining, key=score)
        chosen.append(pick)
        remaining.remove(pick)
    return chosen


@dataclass(frozen=True)
class Choice:
    action: str
    arm: Arm | None
    reason: str
    mean: float
    sd: float


class Atlas:
    """Reuse, probe, retune or discard. A choice is never a deployment certificate."""

    def __init__(self, prior, probes=(), margin=1.03, *, check_layouts=True):
        self.prior = prior
        self.probes = tuple(probes)
        self.threshold = math.log(margin)
        self.check_layouts = check_layouts

    def decide(self, options, seen=(), failures=()):
        options, seen = tuple(options), tuple(seen)
        if not options or len({a.task for a in options}) != 1:
            raise ValueError("one complete task needed")
        if any(x.arm.task == options[0].task for x in self.probes):
            raise ValueError("test task also used for calibration")
        if any(row.arm not in options for row in seen):
            raise ValueError("invalid history")
        tried = {r.arm.id for r in seen} | set(failures)
        left = [a for a in options if a.id not in tried]
        best = max((r.log_gain for r in seen), default=-math.inf)
        if not left:
            return Choice("stop", None, "exhausted", 0, 0)
        model = Posterior(self.prior, self.probes + seen)
        scores = [(a, *model.predict(a)) for a in left]
        pick, mu, sd = max(scores, key=lambda t: t[1] + (0.75 if tried else 0.2) * t[2])
        upper = max(m + 1.10 * s for _, m, s in scores)
        # A near miss warrants a cross-check at two block sizes. This guards
        # against overconfident residual extrapolation from the first layout.
        # The archive replay has its own tuning space and does not take this path.
        if self.check_layouts and seen and best >= math.log(0.80) and options[0].code in SCHEDULES:
            for anchor in ("b128w4s", "b256w4s", "b128w8s", "b256w8s"):
                target = next((entry for entry in scores if entry[0].code == anchor), None)
                if target:
                    a, m, s = target
                    return Choice("retune", a, "check striped coarsening before stopping", m, s)
        if upper < self.threshold and best < self.threshold:
            return Choice("discard", None, "low upper bound", mu, sd)
        if best >= self.threshold and (
            upper < best + 0.025 or (len(seen) >= 3 and best >= mu + 0.35 * sd)
        ):
            return Choice("stop", None, "small expected improvement", mu, sd)
        if len(seen) >= 3 and best < self.threshold and upper < self.threshold + 0.09:
            return Choice("discard", None, "unlikely to clear margin", mu, sd)
        if not tried:
            first = max(options, key=lambda x: self.prior(x)[0])
            if pick == first and mu - 0.35 * sd > self.threshold:
                return Choice("reuse", pick, "source agrees with target prior", mu, sd)
            return Choice("probe", pick, "uncertain transfer", mu, sd)
        return Choice("retune", pick, "posterior update", mu, sd)
