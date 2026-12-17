"""A transparent stress test, not a hardware emulator.

The simulator owns target labels. Policies are passed a source Prior and a
metered, sequential observation interface. No policy name enters the time model.
"""

from __future__ import annotations

import math
import random
import statistics as st
from functools import lru_cache

from .archive import DEVICES, PROFILES, load_panel
from .archive import KNOWN as HUB_KNOWN
from .core import ROOT, SCHEDULES, Task, digest, read
from .metrics import compare, numeric
from .policy import Label, arms

DESIGN = read(ROOT / "protocols/design.json")


def load_tasks(split):
    spec = read(ROOT / "protocols/split.json")
    tasks = []
    for item in spec[split]:
        t = Task(**{k: item[k] for k in ("op", "rows", "cols", "inner", "stride")})
        if t.record() != item:
            raise ValueError("split metadata disagrees with workload")
        tasks.append(t)
    return tasks


def rng(*args):
    return random.Random(int(digest(args)[:16], 16))


def calibration():
    """Only development panels. Restrict to source families to prevent leakage."""
    costs, jitter, fails = [], [], []
    for dev in PROFILES["source"]:
        for fam in HUB_KNOWN:
            panel = load_panel(ROOT / f"traces/panels/{fam}_{dev}.json.gz")
            for row in panel["rows"]:
                ms = row["components_ms"].get("compile_time")
                if numeric(ms) and ms > 0:
                    costs.append(ms / 1000)
                fails.append(row["status"] != "ok")
                if row["status"] == "ok":
                    median = st.median(row["times_ms"])
                    jitter.extend(abs(x / median - 1) for x in row["times_ms"])
    if not costs:
        raise ValueError("missing calibration observations")
    return dict(
        compile_s=sorted(costs),
        median_absolute_relative_deviation=st.median(jitter),
        invalid_fraction=st.fmean(fails),
        calibration_rows=len(fails),
    )


class Scenario:
    """FP32 work/traffic lower bounds plus a declared efficiency and noise model."""

    def __init__(self, device, seed, calibrated, factor=1.0):
        self.device = DEVICES[device]
        self.seed, self.cal, self.factor = seed, calibrated, factor
        self.name = device
        # Latent architecture perturbations cannot be read through Device.
        rnd = rng(seed, device, "latent")
        self.launch = DESIGN["simulation"]["launch_us"] * rnd.uniform(0.8, 1.2)
        self.pref_block = rnd.choice([64, 128, 256])
        self.pref_width = rnd.choice([2, 4, 8])
        self.arch_shift = rnd.gauss(0, 0.07)
        self.noise = min(0.08, max(0.015, calibrated["median_absolute_relative_deviation"] * 2))

    def compile_seconds(self, task, code, phase):
        seconds = rng(self.seed, self.name, task.id, code, phase).choice(self.cal["compile_s"])
        lo, hi = DESIGN["simulation"]["compilation_proxy_bound_s"]
        return max(lo, min(hi, seconds))

    def invalid(self, task, code):
        s = SCHEDULES[code]
        risk = self.cal["invalid_fraction"] * (0.25 + 0.75 * s.block / 128 * s.width / 4)
        return rng(self.seed, self.name, task.id, code, "build").random() < min(0.22, risk)

    @lru_cache(maxsize=65536)
    def time(self, task, code):
        """Return microseconds, using decimal units throughout."""
        m, n, k = task.rows, task.cols, task.inner
        stats = self.device
        count = m * n
        arithmetic = {
            "gemm": 2 * k,
            "distance": 3 * k,
            "axpby": 3,
            "transpose": 0,
            "bias_relu": 2,
            "silu_gate": 12,
        }[task.op]
        words = {
            "gemm": (m * k + n * k + count),
            "distance": (m * k + n * k + count),
            "axpby": 3 * count,
            "transpose": 2 * count,
            "bias_relu": 2 * count + n,
            "silu_gate": 3 * count,
        }[task.op]
        bytes_us = 4 * words / (stats.bandwidth * 1e3)
        flops_us = count * arithmetic / (stats.fp32 * 1e6)
        if task.op == "silu_gate":
            # Transcendental throughput penalty, shared by every implementation.
            flops_us *= 7
        stride = 1 + 0.36 * (task.stride - 1)
        if code in ("vendor", "compiled"):
            # A GEMM library reuses tiles. A fused compiler can avoid the
            # intermediate writes made by a composition of primitive operations.
            vendor = code == "vendor"
            occupancy = min(1.0, max(0.35, count / 180000))
            eff = {
                "gemm": (0.86, 0.78),
                "distance": (0.49, 0.60),
                "axpby": (0.79, 0.74),
                "transpose": (0.76, 0.72),
                "bias_relu": (0.72, 0.77),
                "silu_gate": (0.64, 0.68),
            }
            efficiency = eff[task.op][0 if vendor else 1]
            efficiency *= math.exp(rng(self.seed, stats.name, task.op, code).gauss(0, 0.055))
            launches = 2 if vendor and task.category == "fused" else 1
            traffic = bytes_us * stride * (1.55 if launches > 1 else 1.0)
            t = self.launch * launches + max(traffic, flops_us) / (efficiency * occupancy)
            return self.factor * t

        s = SCHEDULES[code]
        # A block owns B*W outputs. Coarsening improves independent work per
        # thread but reduces the grid. The higher occupancy limit scales with peak.
        grid = math.ceil(count / (s.block * s.width))
        active = grid * s.block
        fill = min(1.0, max(0.22, active / (2200 * math.sqrt(stats.fp32) * stats.wave / 8)))
        coalescing = 1.0 if s.striped or s.width == 1 else 1.0 + 0.085 * math.log2(s.width)
        if task.op == "transpose":
            coalescing *= 2.1
        regs = 16 + s.width * (6 if task.category == "compute" else 3)
        pressure = max(1.0, regs * s.block / 11264)
        ilp = 0.65 + 0.35 * (1 - math.exp(-(s.width - 1)))
        locality = math.exp(
            -0.056 * abs(math.log2(s.block / self.pref_block))
            - 0.045 * abs(math.log2(s.width / self.pref_width))
        )
        rnd = rng(self.seed, stats.name, task.op, code)
        family_shift = rnd.gauss(0, 0.064)
        shape_shift = rng(self.seed, stats.name, task.id, code).gauss(0, 0.037)
        efficiency = 0.9 * fill * ilp * locality / pressure
        efficiency *= math.exp(self.arch_shift + family_shift + shape_shift)
        efficiency = max(0.04, min(0.97, efficiency))
        traffic = bytes_us * stride * coalescing
        if task.category == "compute":
            # These simple kernels do not explicitly tile shared memory.
            # Charge redundant global accesses after an assumed cache reuse factor.
            reuse = 8 * math.sqrt(s.width)
            traffic = max(traffic, 4 * (count + 2 * count * k / reuse) / (stats.bandwidth * 1e3))
            flops_us /= 0.62
        return self.launch + max(traffic, flops_us) / efficiency

    def timing(self, task, code, phase, count):
        # Randomized triplets with common disturbances and independent launch jitter.
        order_rng = rng(self.seed, self.name, task.id, code, phase, "order")
        samples = {key: [] for key in ("vendor", "compiled", "generated")}
        order = list(samples)
        for _ in range(count):
            order_rng.shuffle(order)
            drift = order_rng.gauss(0, self.noise)
            for key in order:
                identity = code if key == "generated" else key
                samples[key].append(
                    self.time(task, identity) * math.exp(drift + order_rng.gauss(0, self.noise))
                )
        return samples

    def observe(self, task, arm, phase="search"):
        compile_s = self.compile_seconds(task, arm.code, phase)
        fail = self.invalid(task, arm.code)
        event = dict(
            task=task.id,
            code=arm.code,
            kind=phase,
            compile_s=compile_s,
            gpu_seconds=compile_s,
            failed=fail,
        )
        if fail:
            return None, event
        times = self.timing(task, arm.code, phase, DESIGN["search_pairs"])
        ref = min(st.median(times[k]) for k in ("compiled", "vendor"))
        ratio = ref / st.median(times["generated"])
        charge = compile_s + 1e-6 * sum(map(sum, times.values()))
        event.update(timing_us=times, gain=ratio, gpu_seconds=charge)
        return Label(arm, math.log(ratio)), event

    def finalist(self, task, arm, checkpoint):
        # Rebuild twice and retain a disjoint score block. Gate results are
        # withheld from subsequent discovery at later checkpoints.
        alpha = DESIGN["familywise_alpha_per_task_policy"] / (2 * len(DESIGN["checkpoints"]))
        checks = []
        charge = 0.0
        for build in (1, 2):
            phase = f"gate-{checkpoint}-{build}"
            t = self.timing(task, arm.code, phase, DESIGN["gate_pairs_per_build"])
            cost = self.compile_seconds(task, arm.code, phase)
            comparison = compare(
                t, margin=DESIGN["minimum_ratio"], alpha=alpha, require_vendor=True
            )
            checks.append(dict(timing_us=t, compile_s=cost, comparison=comparison))
            charge += cost + 1e-6 * sum(map(sum, t.values()))
        score = self.timing(task, arm.code, f"score-{checkpoint}", DESIGN["score_pairs"])
        gain = min(st.median(score[k]) for k in ("vendor", "compiled")) / st.median(
            score["generated"]
        )
        charge += 1e-6 * sum(map(sum, score.values()))
        return dict(
            task=task.id,
            code=arm.code,
            kind="confirmation",
            checks=checks,
            score_us=score,
            accepted=all(c["comparison"]["passes"] for c in checks),
            speed=gain,
            gpu_seconds=charge,
        )

    def prediction_target(self, task, arm):
        if self.invalid(task, arm.code):
            return None
        return math.log(
            min(self.time(task, ref) for ref in ("compiled", "vendor")) / self.time(task, arm.code)
        )


def make_source(calibrated):
    rows = []
    for device in PROFILES["source"]:
        scenario = Scenario(device, DESIGN["seed"], calibrated)
        for task in load_tasks("source"):
            for arm in arms(task):
                _, trial = scenario.observe(task, arm, "source")
                rows.append(dict(trial, device=device))
    return dict(kind="simulation", calibration=calibrated, rows=rows)


def source_labels(source):
    features = {(t.id, a.code): a for t in load_tasks("source") for a in arms(t)}
    labels = {DEVICES[d]: [] for d in PROFILES["source"]}
    seen = set()
    for row in source["rows"]:
        identity = (row["device"], row["task"], row["code"])
        if identity in seen:
            raise ValueError("duplicate source label")
        seen.add(identity)
        a = features[row["task"], row["code"]]
        labels[DEVICES[row["device"]]].append(
            Label(a, -2.0 if row["failed"] else math.log(row["gain"]))
        )
    if len(seen) != len(features) * len(labels):
        raise ValueError("incomplete source archive")
    return labels
