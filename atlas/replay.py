"""Counterfactual search on held-back repetitions of measured GPU workloads."""

from __future__ import annotations

import math
import statistics as st
from functools import lru_cache

from .archive import (
    DEVICES,
    FAMILIES,
    KNOWN,
    PANEL,
    PROFILES,
    REFERENCES,
    complete,
    descriptor,
    gain,
    incumbent,
    load_panel,
    prefix_ok,
    time_ms,
    training,
)
from .core import ROOT, geomean
from .metrics import lower_median, numeric
from .policy import Atlas, Label, Posterior, Prior, covariance, distance, select_probes
from .simulator import DESIGN, rng

REPLAY_METHODS = (
    "forced",
    "scratch",
    "autotune",
    "gp",
    "specs",
    "fixed",
    "atlas",
    "atlas_full",
    "extrapolate",
)
BUDGETS = (8, 16, 32)
ANCHORS = 6
SEEDS = tuple(range(32))


def panels_for(device):
    directory = ROOT / "traces/panels"
    # No source observations from either new family are available to the policies.
    sources = {
        (d, f): load_panel(directory / f"{f}_{d}.json.gz")
        for d in PROFILES["source"]
        for f in KNOWN
    }
    target = {f: load_panel(directory / f"{f}_{device}.json.gz") for f in FAMILIES}
    for f, item in target.items():
        key_panel = load_panel(directory / f"{f}_A100.json.gz")
        if any(item[k] != key_panel[k] for k in ("shape", "params", "keys")):
            raise ValueError("cross-device comparison on different keys")
    return training(sources), target


def price(row):
    # These logged components are proxies for search cost. They do not identify
    # how many GPUs were allocated or whether a worker held a GPU while compiling.
    raw = row["components_ms"]
    values = [
        raw.get(k)
        for k in (
            "compile_time",
            "verification_time",
            "benchmark_time",
            "strategy_time",
            "framework_time",
        )
    ]
    valid = all(numeric(x) and x >= 0 for x in values)
    known = sum(x for x in values if numeric(x) and x >= 0)
    observed = sum(row["times_ms"]) if row["status"] == "ok" else 0.0
    imputed = not valid or known <= 0
    charge = max(known, observed, 5000.0 if imputed else 0.0)
    return dict(trace_s=charge / 1000, recorded_kernel_s=observed / 1000, imputed=imputed)


def measurement(panel, index):
    row = panel["rows"][index]
    return dict(
        family=panel["family"],
        i=index,
        ratio=gain(panel, index, "choose"),
        status="ok" if prefix_ok(row) else "failed",
        **price(row),
    )


def label(panel, a):
    event = measurement(panel, int(a.code[1:]))
    if event["ratio"] is None:
        return None, event
    return Label(a, math.log(event["ratio"])), event


def judge(panel, idx):
    """Held-out middle repetitions for an unpaired gate, last twelve for scoring."""
    if (
        idx is None
        or not complete(panel["rows"][idx])
        or incumbent(panel) is None
        or not complete(panel["rows"][incumbent(panel)])
    ):
        return dict(kept=True, speed=1.0, offered_ratio=None, lower=None)
    ref = incumbent(panel)
    x = panel["rows"][ref]["times_ms"][8:20]
    y = panel["rows"][idx]["times_ms"][8:20]
    # A conservative interval for a ratio of medians, with no artificial pairing.
    tail = 0.05 / (2 * len(BUDGETS))
    lb = lower_median(x, tail) / (-lower_median([-v for v in y], tail))
    ratio = gain(panel, idx, "score")
    kept = lb < DESIGN["minimum_ratio"]
    return dict(kept=kept, speed=1.0 if kept else ratio, offered_ratio=ratio, lower=lb)


def prediction_rows(arms, source, spec, probes, outcome):
    if {r.arm.task for r in probes} & {a.task for a in arms}:
        raise ValueError("calibration/test collision")
    post = Posterior(spec, probes)
    # All forecasts are closed before the evaluator opens the labels.
    predictions = [
        dict(code=a.code, source=source(a)[0], specs=spec(a)[0], probes=post.predict(a)[0])
        for a in arms
    ]
    for a, p in zip(arms, predictions):
        p["observed"] = outcome(a)
    return predictions


def losses(rows):
    ok = [r for r in rows if r["observed"] is not None]
    if not ok:
        return dict(
            eligible=0,
            invalid=len(rows),
            source=None,
            specs=None,
            probes=None,
            reason="no complete candidate and incumbent score pairs",
        )
    result = {"eligible": len(ok), "invalid": len(rows) - len(ok)}
    for metric in ("source", "specs", "probes"):
        errors = [abs(r[metric] - r["observed"]) for r in ok]
        regret = max(r["observed"] for r in ok) - max(ok, key=lambda r: r[metric])["observed"]
        result[metric] = dict(
            mae=st.fmean(errors),
            rmse=math.sqrt(st.fmean(e**2 for e in errors)),
            conditional_log_regret=regret,
            sign=st.fmean((r[metric] > 0) == (r["observed"] > 0) for r in ok),
            top_invalid=max(rows, key=lambda r: r[metric])["observed"] is None,
        )
    return result


def spread_order(arms):
    # Maximin space filling with deterministic ties, no objective labels.
    left = list(arms)
    order = []
    dists = {a: math.inf for a in left}
    while left and len(order) < BUDGETS[-1]:
        a = max(left, key=lambda b: dists[b])
        order.append(a)
        left.remove(a)
        for b in left:
            dists[b] = min(dists[b], distance(a, b))
    return order


@lru_cache(maxsize=80000)
def cached_covariance(a, b):
    return covariance(a, b)


class OnlineGP:
    """Rank-one Cholesky updates for uniform-prior archive GP-UCB."""

    def __init__(self, grid):
        self.factors = {a: [] for a in grid}
        self.mean = dict.fromkeys(grid, 0.0)
        self.var = {a: cached_covariance(a, a) for a in grid}

    def score(self, a):
        return self.mean[a] + 1.75 * math.sqrt(max(0.0, self.var[a]) + (0.45 * 0.25) ** 2)

    def add(self, label, remaining):
        a = label.arm
        norm = math.sqrt(self.var[a] + 0.04**2)
        residual = (max(-1.0, min(1.0, label.log_gain)) - self.mean[a]) / norm
        known = self.factors[a]
        for b in remaining:
            row = self.factors[b]
            proj = (cached_covariance(a, b) - sum(x * y for x, y in zip(known, row))) / norm
            self.mean[b] += proj * residual
            self.var[b] -= proj * proj
            if self.var[b] < -1e-10:
                raise ArithmeticError("negative incremental GP variance")
            row.append(proj)


def replay_task(panel, options, mode, source, spec, calibration, design, seed=0):
    probes, events = (
        calibration if mode in ("atlas", "atlas_full", "fixed", "extrapolate") else ([], [])
    )
    prior = source if mode == "forced" else spec
    policy = Atlas(prior, probes, DESIGN["minimum_ratio"])
    seen = []
    failures = set()
    trials = []
    left = list(options)
    rand = rng("archive", panel["family"], seed)
    rand.shuffle(left)
    online = OnlineGP(options) if mode == "gp" else None
    static = Posterior(prior, probes) if mode == "fixed" else None
    static_order = sorted(left, key=lambda a: -static.predict(a)[0]) if static else None
    stopped = None
    rows = []
    for cap in BUDGETS:
        while len(trials) + len(events) < cap and left and stopped is None:
            action = "retune"
            if mode == "forced":
                if trials:
                    stopped = "forced reuse only"
                    break
                a = max(left, key=lambda x: source(x)[0])
                action = "reuse"
            elif mode == "scratch":
                a = left[0]
            elif mode == "autotune":
                a = design[len(trials)]
            elif mode == "fixed":
                a = static_order[len(trials)]
            elif mode == "gp":
                a = max(left, key=online.score)
            else:
                decision = policy.decide(options, seen, failures)
                a, action = decision.arm, decision.action
                if a is None and mode == "atlas_full":
                    model = Posterior(prior, probes + seen)

                    def continue_score(x):
                        mu, sd = model.predict(x)
                        return mu + 0.75 * sd

                    a = max(left, key=continue_score)
                    action = "retune"
                if a is None:
                    stopped = action
                    break
            left.remove(a)
            datum, e = label(panel, a)
            trials.append(dict(e, action=action))
            if datum is None:
                failures.add(a.id)
            else:
                seen.append(datum)
                if online:
                    online.add(datum, left)
        best = None if stopped == "discard" else max(seen, key=lambda r: r.log_gain, default=None)
        idx = int(best.arm.code[1:]) if best else None
        all_events = events + trials
        rows.append(
            dict(
                cap=cap,
                offered=idx,
                trials=len(trials),
                probes=len(events),
                stop=stopped,
                invalid=sum(e["status"] != "ok" for e in all_events),
                trace_s=sum(e["trace_s"] for e in all_events),
                charged_lookups=len(all_events),
                **judge(panel, idx),
            )
        )
    return dict(mode=mode, seed=seed, trials=trials, results=rows)


def scratch_continuation(panel, mode, trajectory):
    """Replay the same GP choices if there is no class support for transfer.

    Consume the prefix in order. The only stop signal is the discovery ratio.
    Every lookup is billed to the policy, including the unsuccessful ones.
    """
    used = []
    rows = []
    best = None
    stale = 0
    stopped = None
    stream = iter(trajectory["trials"])
    for cap in BUDGETS:
        while len(used) < cap and not stopped:
            event = next(stream)
            used.append(event)
            if event["ratio"] and (best is None or event["ratio"] > best["ratio"]):
                best = event
                stale = 0
            else:
                stale += 1
            if (
                mode == "atlas"
                and best is not None
                and best["ratio"] >= DESIGN["minimum_ratio"]
                and stale >= 4
            ):
                stopped = "stop"
        idx = None if best is None else best["i"]
        rows.append(
            dict(
                cap=cap,
                offered=idx,
                trials=len(used),
                probes=0,
                stop=stopped,
                invalid=sum(e["status"] != "ok" for e in used),
                trace_s=sum(e["trace_s"] for e in used),
                charged_lookups=len(used),
                **judge(panel, idx),
            )
        )
    return dict(
        mode=mode,
        seed=trajectory["seed"],
        trials=used,
        results=rows,
        routing="discard unsupported source class",
    )


def replay(device):
    sources, target = panels_for(device)
    src = Prior(sources, DEVICES[device], "source")
    spec = Prior(sources, DEVICES[device], "specs")
    # Domain and trial identities are supplied without performance fields.
    options = {f: [descriptor(t, i) for i in range(REFERENCES, PANEL)] for f, t in target.items()}
    episodes = {}
    for f, panel in target.items():
        # For a familiar task, calibrate on the OTHER familiar operator.
        # For a new family, use only familiar operators. Each episode starts fresh.
        anchors = [a for known in KNOWN if known != f for a in options[known]]
        plans = {
            "adaptive": select_probes(spec, anchors, ANCHORS),
            "fixed": spread_order(anchors)[:ANCHORS],
        }
        probes = {}
        for design, plan in plans.items():
            results = [label(target[a.family], a) for a in plan]
            probes[design] = ([obs for obs, _ in results if obs], [e for _, e in results])

        def outcome(a):
            result = gain(panel, int(a.code[1:]), "score")
            return math.log(result) if result else None

        forecast = prediction_rows(options[f], src, spec, probes["adaptive"][0], outcome)
        grid = spread_order(options[f])
        runs = []
        for mode in REPLAY_METHODS:
            if mode in ("atlas", "atlas_full") and not spec.supports(options[f][0]):
                traces = [r for r in runs if r["mode"] == "gp"]
                if len(traces) != len(SEEDS):
                    raise ValueError("incomplete GP seed set")
                runs.extend(scratch_continuation(panel, mode, t) for t in traces)
                continue
            for seed in SEEDS if mode in ("scratch", "gp") else [0]:
                pair = probes["fixed" if mode == "fixed" else "adaptive"]
                runs.append(replay_task(panel, options[f], mode, src, spec, pair, grid, seed))
        incumbent_cost = sum(price(r)["trace_s"] for r in panel["rows"][:REFERENCES])
        episodes[f] = dict(
            incumbent=incumbent(panel),
            incumbent_setup_trace_s=incumbent_cost,
            incumbent_score_ms=time_ms(panel["rows"][incumbent(panel)], "score")
            if incumbent(panel) is not None
            else None,
            calibration={mode: p[1] for mode, p in probes.items()},
            runs=runs,
            predictions=forecast,
            losses=losses(forecast),
        )
    return dict(kind="measured-table replay", device=device, episodes=episodes)


def replay_summary(result):
    out = []
    for mode in REPLAY_METHODS:
        for cap in BUDGETS:
            families = []
            for f, episode in result["episodes"].items():
                rows = [
                    row
                    for run in episode["runs"]
                    if run["mode"] == mode
                    for row in run["results"]
                    if row["cap"] == cap
                ]
                families.append(
                    dict(
                        family=f,
                        speed=geomean(r["speed"] for r in rows),
                        selected=st.fmean(not r["kept"] for r in rows),
                        trace_s=st.fmean(r["trace_s"] for r in rows),
                        trials=st.fmean(r["charged_lookups"] for r in rows),
                        invalid=st.fmean(r["invalid"] for r in rows),
                    )
                )
            out.append(
                dict(
                    policy=mode,
                    checkpoint=cap,
                    speed=geomean(r["speed"] for r in families),
                    selected=st.fmean(r["selected"] for r in families),
                    trace_s=sum(r["trace_s"] for r in families),
                    trials=sum(r["trials"] for r in families),
                    invalid=sum(r["invalid"] for r in families),
                    families=families,
                )
            )
    return out
