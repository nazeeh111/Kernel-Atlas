"""Calculate conditional repeatability at the same checkpoint and accounting price."""

from __future__ import annotations

import argparse
import csv
import io
import math
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path

from atlas.checks import equivalent
from atlas.core import atomic, digest, file_hash, read, save
from atlas.metrics import numeric, quantile
from stability import inputs, law, rebuild
from stability.inputs import ASSOCIATIONS, REPS, RULES, TASKS, TRACES

ALPHA = 0.05 / (23 * len(ASSOCIATIONS) * len(RULES))
TARGET = 0.95


def price_check(own, reference):
    """A point is (suite speed, accepted count, cost, tokens, source)."""
    a, n, c, t, setup = own
    b, m, d, u, extra = reference
    if not (
        min(a, b, c, d) > 0
        and all(numeric(v) for v in (*own, *reference))
        and type(n) is int
        and type(m) is int
        and 0 <= min(n, m) <= max(n, m) <= 24
        and type(t) is int
        and type(u) is int
        and t >= 0
        and u > 0
        and setup > 0
        and extra == 0
    ):
        raise ValueError("ineligible comparison")
    checks = (a >= b, n >= m, 2 * c <= d, 2 * t <= u)
    return (*checks, all(checks), all(checks) and 2 * (c + setup) <= d)


def points(panel, mode, j):
    current = {}
    for name, row in panel["scenario"]["points"].items():
        s = panel["series"][mode][name]
        current[name] = (
            s["speed"][j],
            s["mask"][j].bit_count(),
            s["worker"][j],
            row["tokens"],
            row["source"],
        )
    return current


def fastest(values, agents):
    return max(agents, key=lambda k: (values[k][0], values[k][1], -values[k][2]))


def differences(a, b):
    return sum(
        1 << i
        for i, tid in enumerate(TASKS)
        if a["offered"].get(tid) != b["offered"].get(tid)
    )


def matches(primary, reference, delta):
    return primary == reference and not (primary & delta)


def ids(p):
    return {inputs.offer_key(k, v) for k, v in p["offered"].items()}


def comparison(panel, mode, rule):
    if mode not in ASSOCIATIONS or rule not in RULES:
        raise ValueError("unknown panel contrast")
    s = panel["scenario"]
    names = s["agents"]
    old = s["fixed"]
    choice = s["choice"]
    a = s["points"][choice]
    fields = ("speed", "coverage", "half_time", "half_tokens", "joint", "cold")
    counts = Counter()
    selected = Counter()
    ties = Counter()
    ratios = []
    passes = []
    diff = {n: differences(a, s["points"][n]) for n in names}
    data = panel["series"][mode]
    for j in range(REPS):
        x = points(panel, mode, j)
        ref = old if rule == "fixed" else fastest(x, names)
        selected[ref] += 1
        verdict = price_check(x[choice], x[ref])
        counts.update(k for k, v in zip(fields, verdict, strict=True) if v)
        value = x[choice][0] / x[ref][0]
        ratios.append(value)
        if value == 1:
            ties["speed_ties"] += 1
        same = matches(data[choice]["mask"][j], data[ref]["mask"][j], diff[ref])
        if same and value != 1.0 and mode == "shared":
            raise ValueError("equal programs have different shared observations")
        ties["identical_choices"] += same
        ties["identical_on_pass"] += same and verdict[4]
        passes.append(int(verdict[4]))
    exact = law.lower(counts["joint"], REPS, ALPHA)
    p = law.upper_tail(counts["joint"], REPS, TARGET)
    if (p <= ALPHA) != (exact >= TARGET):
        raise ArithmeticError("inconsistent binomial test and bound")
    analytic = None
    if rule == "fixed":
        b = s["points"][old]
        analytic = law.coverage_match(
            ids(a),
            ids(b),
            {k: r["probability"] for k, r in panel["offers"].items()},
            mode == "shared",
        )
    row = {k: s[k] for k in ("profile", "seed", "cap", "choice", "fixed", "was_passed")}
    row.update(clocks=mode, reference=rule, repeats=REPS)
    row.update({k: counts[k] for k in fields})
    row.update(
        lower=exact,
        at_least_95=exact >= TARGET,
        changed_agent=REPS - selected[old],
        analytic_coverage=analytic,
        coverage_fraction=counts["coverage"] / REPS,
        speed_low=quantile(ratios, 0.025),
        speed_median=st.median(ratios),
        speed_high=quantile(ratios, 0.975),
    )
    row.update(
        {k: ties[k] for k in ("speed_ties", "identical_choices", "identical_on_pass")}
    )
    row.update({k: selected[k] for k in inputs.AGENTS})
    return row, passes


def bitset(text):
    """A count and individual flags in little-endian repetition order."""
    if not isinstance(text, str) or len(text) != REPS // 4:
        raise ValueError("incomplete acceptance bitmap")
    b = bytes.fromhex(text)
    if b.hex() != text:
        raise ValueError("invalid bitmap encoding")
    return int.from_bytes(b, "little")


def offers(panel):
    s = panel["scenario"]
    rows = []
    for key, r in panel["offers"].items():
        t, code = key.split("/")
        for owner, v in r["owners"].items():
            accepted = bool(s["points"][owner]["mask"] & (1 << TASKS.index(t)))
            other = min(r["owners"])
            passes = bitset(v["admissions"]).bit_count()
            common = bitset(r["owners"][other]["admissions"]).bit_count()
            rows.append(
                {
                    "profile": s["profile"],
                    "seed": s["seed"],
                    "cap": s["cap"],
                    "task": t,
                    "code": code,
                    "owner": owner,
                    "chosen_policy": owner == s["choice"],
                    "shared_owner": other,
                    "previously_admitted": accepted,
                    "nominal_speed": min(r["nominal_us"][:2]) / r["nominal_us"][2],
                    "probability": r["probability"],
                    "shared_count": common,
                    "separate_count": passes,
                }
            )
    return rows


def read_records(directory, root, builds):
    manifest = read(directory / "complete.json")
    journal = read(directory / "starts.json")
    cases = inputs.scenarios()
    records = manifest["records"]
    if not (
        manifest["lock"] == journal["lock"] == root
        and manifest["builds"] == journal["builds"] == builds
        and manifest["journal"] == digest(journal)
        and manifest["gpu_action"] == "keep"
        and manifest["allocation_gpu_hours"] is None
        and manifest["new_model_tokens"] == 0
        and len(records) == len(cases)
        and {p.name for p in directory.glob("*.json.gz")}
        == {r["filename"] for r in records}
    ):
        raise ValueError("inconsistent panel index")
    events = {}
    k = 0
    for e in journal["events"]:
        if e["index"] != k:
            raise ValueError("wrong start order")
        if e["state"] == "interrupted":
            continue
        if not numeric(e["seconds"]) or e["seconds"] <= 0:
            raise ValueError("unpriced execution")
        if e["state"] == "failed":
            continue
        if e["state"] not in ("complete", "recovered"):
            raise ValueError("incomplete clock run")
        events[k] = e["seconds"]
        k += 1
    if len(events) != len(cases):
        raise ValueError("missing completed draw")
    for j, (c, m) in enumerate(zip(cases, records, strict=True)):
        f = directory / f"draw-{j:02d}.json.gz"
        if m != {"index": j, "filename": f.name, "sha256": file_hash(f)}:
            raise ValueError("inconsistent record")
        saved = inputs.unpack(f)
        panel = saved["panel"]
        if (
            saved["digest"] != digest(panel)
            or saved["cpu_wall_s"] != events[j]
            or panel["repetitions"] != REPS
            or panel["lock"] != root
            or panel["builds"] != builds
            or set(panel["series"]) != set(ASSOCIATIONS)
            or any(
                panel["scenario"][field] != v
                for field, v in c.items()
                if field != "prices"
            )
        ):
            raise ValueError("inconsistent case")
        from stability.validate import verify_dimensions

        verify_dimensions(panel)
        yield panel


def transition(rows):
    n = sum(int(r["previously_admitted"]) for r in rows)

    def change(name):
        added = sum(r[name] for r in rows if not r["previously_admitted"]) / REPS
        lost = sum(REPS - r[name] for r in rows if r["previously_admitted"]) / REPS
        return {"gained": added, "lost": lost, "admissions": n + added - lost}

    return {
        "offers": len(rows),
        "original": n,
        "expected": math.fsum(r["probability"] for r in rows),
        "with_5_to_95_percent_chance": sum(
            0.05 <= r["probability"] <= 0.95 for r in rows
        ),
        "shared": change("shared_count"),
        "separate": change("separate_count"),
    }


def analyze(directory, builddir, root):
    checked = read(builddir / "checks.json")
    equivalent(checked, rebuild.review(builddir, root))
    by = defaultdict(list)
    results = []
    items = []
    charges = {m: [] for m in ASSOCIATIONS}
    prefix = []
    for panel in read_records(directory, root, digest(checked)):
        for mode in ASSOCIATIONS:
            for rule in RULES:
                row, passes = comparison(panel, mode, rule)
                results.append(row)
                by[mode, rule].append(passes)
            for name, point in panel["scenario"]["points"].items():
                total = math.fsum(panel["series"][mode][name]["worker"])
                prior = (
                    point["worker"] - point["terminal_build"] - point["terminal_launch"]
                )
                charges[mode].append(total - prior * REPS)
                if mode == "shared":
                    prefix.append(prior)
        items.extend(offers(panel))
    if len(results) != 92 or len(items) != 953 or len(prefix) != 104:
        raise ValueError("missing audit group")
    views = {}
    for (mode, rule), outcomes in by.items():
        rows = [r for r in results if (r["clocks"], r["reference"]) == (mode, rule)]
        totals = list(map(sum, zip(*outcomes, strict=True)))
        original = [r for r in rows if r["was_passed"]]
        views[mode + "_" + rule] = {
            "mean_joint": st.fmean(totals),
            "low": quantile(totals, 0.025),
            "high": quantile(totals, 0.975),
            "distribution_of_counts": {str(i): totals.count(i) for i in range(24)},
            "from_original_passes": math.fsum(r["joint"] for r in original) / REPS,
            "joint_cold": sum(r["cold"] for r in rows),
            "changed_reference": sum(r["changed_agent"] for r in rows) / (23 * REPS),
            "at_least_95": sum(r["at_least_95"] for r in rows),
            "original_at_least_95": sum(r["at_least_95"] for r in original),
            "identical_on_pass": sum(r["identical_on_pass"] for r in rows),
            "joint": sum(totals),
            "checks": {
                f: sum(r[f] for r in rows) / REPS
                for f in ("speed", "coverage", "half_time", "half_tokens")
            },
        }
    winners = sorted({(r["profile"], r["seed"]) for r in results if r["was_passed"]})
    stable = [
        list(k)
        for k in winners
        if all(r["at_least_95"] for r in results if (r["profile"], r["seed"]) == k)
    ]
    groups = {
        "all": items,
        "transfer": [v for v in items if v["chosen_policy"]],
        "controls": [v for v in items if not v["chosen_policy"]],
    }
    journal = read(directory / "starts.json")
    report = {
        "scope": "conditional post-selection measurement variability on 23 opened simulations",
        "lock": root,
        "per_offer": REPS,
        "per_test_tail": ALPHA,
        "original_warm_passes": len(winners),
        "repeatable_original_passes": stable,
        "by_condition": views,
        "transitions": {k: transition(group) for k, group in groups.items()},
        "max_abs_coverage_rate_error": max(
            abs(r["coverage_fraction"] - r["analytic_coverage"])
            for r in results
            if r["reference"] == "fixed"
        ),
        "max_abs_individual_gate_rate_error": max(
            abs(r["probability"] - r["separate_count"] / REPS) for r in items
        ),
        "cost": {
            "new_model_tokens": 0,
            "actual_gpu_hours": None,
            "simulated_reconfirmations": len(items) * REPS,
            "simulated_triplets": len(items) * REPS * 103,
            "additional_modeled_worker_s": math.fsum(charges["separate"]),
            "counterfactual_shared_full_logical_charge_s": math.fsum(charges["shared"]),
            "existing_search_prefix_s_once": math.fsum(prefix),
            "cpu_checks_and_builds_s": checked["cpu_wall_s"],
            "cpu_build_attempts_including_failures": checked["attempts"],
            "panel_generation_and_audit_wall_s": math.fsum(
                e["seconds"] for e in journal["events"] if "seconds" in e
            ),
            "failed": sum(e["state"] == "failed" for e in journal["events"]),
            "interrupted_without_duration": sum(
                e["state"] == "interrupted" for e in journal["events"]
            ),
        },
        "gpu_action": "keep",
        "physical_savings_verified": None,
    }
    return report, results, items


def write(out, summary, results, items):
    out.mkdir(parents=True, exist_ok=True)
    for key, rows in (("comparisons", results), ("offers", items)):
        f = io.StringIO()
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        atomic(out / (key + ".csv"), f.getvalue())
    save(out / "summary.json", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panels", type=Path, default=TRACES / "panels")
    p.add_argument("--builds", type=Path, default=TRACES / "builds")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    report, rows, items = analyze(args.panels, args.builds, inputs.check())
    write(args.out, report, rows, items)
    for k, r in report["by_condition"].items():
        print(k, r["mean_joint"], r["low"], r["high"], r["changed_reference"])
    print("repeatable", report["repeatable_original_passes"])
