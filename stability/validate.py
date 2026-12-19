"""Independent checks of the raw confirmation panels and decision ledger.

The reader does not import the new Monte Carlo generator, probability recurrence
or summary routines. The default path requires only the standard library.
With --regenerate it also reconstructs every triplet using NumPy.
"""

from __future__ import annotations

import argparse
import math
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path

from atlas.checks import equivalent
from atlas.core import ROOT, digest, file_hash, read, save
from scripts import recount
from stability.inputs import PREVIOUS, REPS, TASKS, TRACES, check, scenarios, unpack
from stability.rebuild import review

MODES = ("shared", "separate")
SOURCES = ("fixed", "reselected")


def demand(ok, label):
    if not ok:
        raise ValueError(label)


def close(a, b):
    demand(
        math.isfinite(a)
        and math.isfinite(b)
        and math.isclose(a, b, rel_tol=2.0e-11, abs_tol=2.0e-12),
        "numerical mismatch",
    )


def critical():
    """Smallest binomial count whose p=.95 tail is at most 1/1840, exactly."""
    total = 0
    denom = 20**REPS
    for k in range(REPS, -1, -1):
        total += math.comb(REPS, k) * 19**k
        if total * 1840 > denom:
            return k + 1
    raise ArithmeticError("missing critical value")


def gate_law(nominal, sigma):
    """Integrate one ratio conditional on the other (correlation 1/2).

    Sum the four-cell multinomial explicitly. There is no recurrence or
    conditioning on the generated shock here.
    """
    v, c, g = nominal
    a, b = [math.log(g * 1.03 / t) / (math.sqrt(2) * sigma) for t in (v, c)]

    def cdf(x):
        return 0.5 * math.erfc(-x / math.sqrt(2))

    def mass(n):
        top = min(10.0, max(-10.0, a))
        dx = (top + 10) / n

        def density(i):
            x = -10.0 + dx * i
            return (
                math.exp(-0.5 * x * x)
                / math.sqrt(2 * math.pi)
                * cdf((b - 0.5 * x) / math.sqrt(0.75))
            )

        pieces = [density(0), density(n)]
        pieces.extend(density(i) * (4 if i % 2 else 2) for i in range(1, n))
        return math.fsum(pieces) * dx / 3

    p, q = cdf(a), cdf(b)
    # Richardson correction for the fourth-order composite rule.
    both = (16 * mass(1024) - mass(512)) / 15
    both = max(max(0.0, p + q - 1), min(both, p, q))
    neither = max(0.0, 1 - p - q + both)
    parts = []
    for i in range(8):
        for j in range(8 - i):
            for k in range(8 - i):
                n = 31 - i - j - k
                ways = (
                    math.comb(31, i) * math.comb(31 - i, j) * math.comb(31 - i - j, k)
                )
                parts.append(
                    ways * both**i * (p - both) ** j * (q - both) ** k * neither**n
                )
    return min(1.0, math.fsum(parts) ** 2)


def scalar(triplets):
    demand(
        len(triplets) == 103
        and all(
            len(row) == 3
            and all(type(t) in (int, float) and math.isfinite(t) and t > 0 for t in row)
            for row in triplets
        ),
        "raw clock",
    )
    passed = all(
        sum(t[j] / t[2] >= 1.03 for t in triplets[a : a + 31]) >= 24
        for a in [0, 31]
        for j in [0, 1]
    )
    x, y, z = map(st.median, zip(*triplets[62:], strict=True))
    return passed, min(x, y) / z, math.fsum(map(sum, triplets)) * 1.0e-6


def replay(seed, nominal, sigma, case):
    """Full independent evaluation. Use sorted score columns and event counts."""
    import numpy as np

    demand(np.__version__ == "2.3.5", "requires NumPy 2.3.5")
    rng = np.random.Generator(np.random.PCG64(int(seed, 16)))
    z = rng.standard_normal((REPS, 103, 4))
    cols = [
        m * np.exp(sigma * (z[:, :, j + 1] + z[:, :, 0])) for j, m in enumerate(nominal)
    ]
    demand(
        np.allclose(
            np.column_stack([x[0] for x in cols]),
            case["triplets"],
            rtol=2.0e-13,
            atol=0,
        ),
        "first block mismatch",
    )
    admitted = np.ones(REPS, dtype=bool)
    for j in (0, 1):
        for offset in (0, 31):
            s = slice(offset, offset + 31)
            successes = np.sum(cols[j][:, s] / cols[2][:, s] >= 1.03, axis=1)
            admitted &= successes >= 24
    demand(
        np.packbits(admitted, bitorder="little").tobytes().hex() == case["admissions"],
        "gate drift",
    )
    ref1, ref2, gen = [np.sort(t[:, 62:], axis=1)[:, 20] for t in cols]
    return np.where(admitted, np.minimum(ref1, ref2) / gen, 1.0), sum(
        t.sum(axis=1) for t in cols
    ) * 1.0e-6


def probability_of_match(left, right, probs, shared):
    if shared:
        left, right = left - right, right - left

    def counts(names):
        v = [1.0]
        for k in sorted(names):
            y = probs[k]
            v = [a * (1 - y) + b * y for a, b in zip([*v, 0.0], [0.0, *v], strict=True)]
        return v

    x, y = counts(left), counts(right)
    return math.fsum(a * math.fsum(y[: j + 1]) for j, a in enumerate(x))


def verify_dimensions(panel):
    if panel["repetitions"] != REPS or set(panel["series"]) != set(MODES):
        raise ValueError("incomplete observation modes")
    for mode in MODES:
        data = panel["series"][mode]
        if set(data) != set(panel["scenario"]["points"]):
            raise ValueError("different participant set")
        for point in data.values():
            if set(point) != {"mask", "speed", "worker"} or any(
                type(x) is not list or len(x) != REPS for x in point.values()
            ):
                raise ValueError("a repeat vector has the wrong length")
            if not all(type(m) is int and 0 <= m < (1 << 24) for m in point["mask"]):
                raise ValueError("bad admission mask")
            if not all(
                type(x) is float and 0 < x < math.inf
                for k in ("worker", "speed")
                for x in point[k]
            ):
                raise ValueError("bad measurement")


def validate_offers(panel, meta, full):
    """Check owner, cap, source, first timing repeat, masks and full bill."""
    verify_dimensions(panel)
    if full:
        import numpy as np

        from atlas.simulator import Scenario
        from stability.rebuild import TASKS as workloads

        sc = Scenario(
            panel["scenario"]["device"], meta["seed"], recount.SOURCE["calibration"]
        )
        close(sc.noise, panel["sigma"])
    data = panel["scenario"]["points"]
    expected = defaultdict(dict)
    demand(set(data) == set(meta["prices"]), "policy coverage")
    for method, summary in data.items():
        price = meta["prices"][method]
        _, path, device = recount.path_for(meta["profile"], meta["seed"], method)
        blob = unpack(path)
        run = blob.get("run", blob)
        demand(
            (run["device"], run["seed"], run["policy"])
            == (device, meta["seed"], method)
            and panel["scenario"]["device"] == device,
            "episode identity",
        )
        demand(
            summary["tokens"] == int(price["tokens"])
            and summary["attempts"] == int(price["attempts"])
            and summary["failures"] == int(price["failures"]),
            "discovery counters changed",
        )
        close(summary["source"], run["source_s"])
        close(summary["worker"], float(price["gpu_seconds"]))
        close(summary["speed"], float(price["speed"]))
        chosen = {}
        bill = 0.0
        build = 0.0
        mask = 0
        for f in run["families"]:
            for task in f["tasks"]:
                for q in task["confirmations"]:
                    if q["checkpoint"] != meta["cap"]:
                        continue
                    accepted, _, total = recount.gate(q, device, meta["seed"])
                    tid = q["task"]
                    demand(tid not in chosen, "duplicate final")
                    chosen[tid] = q["code"]
                    expected[tid + "/" + q["code"]][method] = digest(q)
                    bill += total
                    build += sum(b["compile_s"] for b in q["checks"])
                    mask |= int(accepted) << TASKS.index(tid)
        equal = (
            summary["offered"] == chosen
            and summary["mask"] == mask
            and mask.bit_count() == int(price["admissions"])
        )
        demand(equal, "original finalist set")
        close(summary["terminal_launch"], bill - build)
        close(summary["terminal_build"], build)
    demand(set(expected) == set(panel["offers"]), "program coverage")
    samples = {}
    probs = {}
    first = {}
    for k, methods in expected.items():
        offered = panel["offers"][k]
        mu = offered["nominal_us"]
        demand(
            len(mu) == 3 and min(mu) > 0 and all(map(math.isfinite, mu)), "bad nominal"
        )
        if full:
            tid, code = k.split("/")
            direct = [sc.time(workloads[tid], v) for v in ("vendor", "compiled", code)]
            equivalent(direct, mu)
        probs[k] = gate_law(mu, panel["sigma"])
        demand(
            abs(offered["probability"] - probs[k]) < 2e-9, "analytical gate mismatch"
        )
        demand(
            set(methods) == set(offered["owners"])
            and set(methods.values()) == {offered["original_sha256"]},
            "wrong submitters",
        )
        for owner, draw in offered["owners"].items():
            seed = digest(
                [
                    "repeat-terminal-v1",
                    PREVIOUS,
                    meta["profile"],
                    meta["seed"],
                    meta["cap"],
                    k,
                    owner,
                ]
            )[:32]
            demand(seed == draw["seed"], "changed timing stream")
            first[k, owner] = scalar(draw["triplets"])
            bitmap = bytes.fromhex(draw["admissions"])
            demand(
                len(bitmap) * 8 == REPS and bitmap[0] & 1 == int(first[k, owner][0]),
                "first gate",
            )
            if full:
                samples[k, owner] = replay(seed, mu, panel["sigma"], draw)
    demand(set(panel["series"]) == set(MODES), "missing clock mode")
    for mode, series in panel["series"].items():
        demand(set(series) == set(data), "changed participants")
        for method, values in series.items():
            row = data[method]
            threshold = row["worker"] - row["terminal_launch"]
            scores = []
            times = []
            masks = [0] * REPS
            if full:
                gains = np.ones(REPS)
                seconds = np.full(REPS, threshold)
            for tid, code in row["offered"].items():
                key = tid + "/" + code
                owner = method if mode == "separate" else min(expected[key])
                entry = panel["offers"][key]["owners"][owner]
                bits = bytes.fromhex(entry["admissions"])
                flag = 1 << TASKS.index(tid)
                for i, byte in enumerate(bits):
                    while byte:
                        index = (byte & -byte).bit_length() - 1
                        masks[8 * i + index] |= flag
                        byte &= byte - 1
                keep, score, price = first[key, owner]
                scores.append(score if keep else 1.0)
                times.append(price)
                if full:
                    gain, secs = samples[key, owner]
                    gains *= gain
                    seconds += secs
            demand(
                set(values) == {"mask", "speed", "worker"}
                and all(len(v) == REPS for v in values.values())
                and values["mask"] == masks,
                "wrong admission series",
            )
            demand(
                all(
                    type(x) is float and 0 < x < math.inf
                    for k in ("speed", "worker")
                    for x in values[k]
                ),
                "invalid bill",
            )
            close(values["speed"][0], math.prod(scores) ** (1 / 24))
            close(values["worker"][0], threshold + math.fsum(times))
            if full:
                demand(
                    np.allclose(
                        gains ** (1 / 24), values["speed"], rtol=2.0e-13, atol=0
                    ),
                    "full score",
                )
                demand(
                    np.allclose(seconds, values["worker"], rtol=2.0e-13, atol=0),
                    "full worker time",
                )
    return probs


def audit_tables(panel, case, probs, checked, rolls, threshold):
    """Recompute point comparisons from the repeated masks and elapsed seconds."""
    items = panel["scenario"]["points"]
    a = case["choice"]
    original = case["fixed"]

    def keys(m):
        return {k + "/" + v for k, v in items[m]["offered"].items()}

    for mode in MODES:
        v = panel["series"][mode]
        for rule in SOURCES:
            row = checked.pop((case["profile"], case["seed"], mode, rule))
            demand(
                row["choice"] == a
                and int(row["cap"]) == case["cap"]
                and row["fixed"] == original
                and int(row["repeats"]) == REPS
                and row["was_passed"] == str(case["was_passed"]),
                "wrong scenario",
            )
            hits = Counter()

            def rank(j, m, v=v):
                return (
                    -v[m]["speed"][j],
                    -v[m]["mask"][j].bit_count(),
                    v[m]["worker"][j],
                )

            if rule == "fixed":
                close(
                    float(row["analytic_coverage"]),
                    probability_of_match(
                        keys(a), keys(original), probs, mode == "shared"
                    ),
                )
            for j in range(REPS):
                r = (
                    original
                    if rule == "fixed"
                    else min(case["agents"], key=lambda m: rank(j, m))
                )
                hits[r] += 1
                hits["changed_agent"] += r != original
                x, n, c = rank(j, a)
                y, k, d = rank(j, r)
                hits["speed"] += x <= y
                hits["coverage"] += n <= k
                hits["half_time"] += c <= d / 2
                hits["half_tokens"] += items[a]["tokens"] <= items[r]["tokens"] / 2
                yes = (
                    x <= y
                    and n <= k
                    and c <= d / 2
                    and items[a]["tokens"] <= items[r]["tokens"] / 2
                )
                hits["joint"] += yes
                hits["cold"] += yes and c + items[a]["source"] <= d / 2
                mask = v[a]["mask"][j]
                same = mask == v[r]["mask"][j] and all(
                    not (mask >> i & 1)
                    or items[a]["offered"][t] == items[r]["offered"][t]
                    for i, t in enumerate(TASKS)
                )
                hits["identical_choices"] += same
                hits["identical_on_pass"] += same and yes
                hits["speed_ties"] += x == y
                rolls[mode, rule][j] += yes
            for k in (
                "joint",
                "cold",
                "changed_agent",
                "speed",
                "coverage",
                "half_time",
                "half_tokens",
                "identical_choices",
                "identical_on_pass",
                "speed_ties",
                *case["agents"],
            ):
                demand(int(row[k]) == hits[k], "decision drift " + k)
            demand(
                str(hits["joint"] >= threshold) == row["at_least_95"],
                "incorrect exact threshold",
            )
            demand(
                (float(row["lower"]) >= 0.95) == (hits["joint"] >= threshold),
                "wrong bound side",
            )


def reader(folder, output, *, regenerate=False, assembly=False):
    """Issue independent validation counts. No change to any archival comparison."""
    import contextlib

    from stability.inputs import table

    root = check()
    builds = review(folder / "builds", root, full=assembly)
    equivalent(builds, read(folder / "builds/checks.json"))
    completion = read(folder / "panels/complete.json")
    log = read(folder / "panels/starts.json")
    demand(
        log["lock"] == root == completion["lock"]
        and completion["journal"] == digest(log)
        and digest(builds) == completion["builds"] == log["builds"],
        "unbound execution",
    )
    data = read(output / "summary.json")
    demand(
        data["lock"] == root
        and data["physical_savings_verified"] is None
        and data["gpu_action"] == "keep",
        "no release authority",
    )
    checks = table(output / "comparisons.csv")
    offers = table(output / "offers.csv")
    checked = {
        (r["profile"], int(r["seed"]), r["clocks"], r["reference"]): r for r in checks
    }
    nominations = {
        (r["profile"], int(r["seed"]), r["owner"], r["task"] + "/" + r["code"]): r
        for r in offers
    }
    demand(
        len(checked) == len(checks) == 92 and len(nominations) == len(offers) == 953,
        "wrong sample",
    )
    threshold = critical()
    rolls = {(mode, rule): [0] * REPS for mode in MODES for rule in SOURCES}
    totals = []
    confirmed = 0
    with contextlib.ExitStack() as stack:
        if regenerate:
            from challenge.runs import register
            from followup.experiment import registered

            stack.enter_context(registered())
            stack.enter_context(register())
        for i, (case, m) in enumerate(
            zip(scenarios(), completion["records"], strict=True)
        ):
            path = folder / "panels" / f"draw-{i:02d}.json.gz"
            demand(
                m == {"index": i, "filename": path.name, "sha256": file_hash(path)},
                "panel file",
            )
            record = unpack(path)
            panel = record["panel"]
            demand(
                panel["lock"] == root
                and panel["builds"] == digest(builds)
                and panel["repetitions"] == REPS
                and panel["numpy"] == "2.3.5"
                and panel["generator"] == "PCG64 / standard_normal"
                and panel["sigma"] > 0
                and digest(panel) == record["digest"],
                "panel identity",
            )
            demand(
                all(
                    panel["scenario"][k] == v for k, v in case.items() if k != "prices"
                ),
                "changed case",
            )
            probs = validate_offers(panel, case, regenerate)
            confirmed += len(probs)
            audit_tables(panel, case, probs, checked, rolls, threshold)
            for k, r in panel["offers"].items():
                for owner in r["owners"]:
                    n = nominations.pop((case["profile"], case["seed"], owner, k))
                    close(float(n["probability"]), r["probability"])
                    for mode in MODES:
                        sel = owner if mode == "separate" else min(r["owners"])
                        b = bytes.fromhex(r["owners"][sel]["admissions"])
                        demand(
                            int(n[mode + "_count"])
                            == sum(byte.bit_count() for byte in b),
                            "wrong gate count",
                        )
            for name, p in panel["scenario"]["points"].items():
                prefix = p["worker"] - (p["terminal_build"] + p["terminal_launch"])
                totals.extend(
                    x - prefix for x in panel["series"]["separate"][name]["worker"]
                )
            if regenerate:
                print("Regenerated", i, case["profile"], len(probs), flush=True)
    demand(not nominations and not checked and confirmed == 517, "unreconciled outputs")
    close(data["cost"]["additional_modeled_worker_s"], math.fsum(totals))
    demand(
        data["cost"]["new_model_tokens"] == 0
        and data["cost"]["actual_gpu_hours"] is None,
        "improper resource claim",
    )
    for (m, k), probes in rolls.items():
        ref = data["by_condition"][m + "_" + k]
        equivalent(sum(probes), ref["joint"])
        equivalent(
            {str(n): probes.count(n) for n in range(24)}, ref["distribution_of_counts"]
        )
    qualified = sorted(
        {(r["profile"], int(r["seed"])) for r in checks if r["was_passed"] == "True"}
    )
    stable = [
        list(key)
        for key in qualified
        if all(
            int(r["joint"]) >= threshold
            for r in checks
            if (r["profile"], int(r["seed"])) == key
        )
    ]
    demand(
        len(qualified) == 3 and stable == data["repeatable_original_passes"],
        "wrong repeatability count",
    )
    return {
        "lock": root,
        "cohorts": 23,
        "comparisons": sum(map(len, rolls.values())) * 23,
        "terminal_programs": confirmed,
        "individual_offers": len(offers),
        "exact_pass_cutoff": threshold,
        "rebuilt_cases": builds["functional_cases"],
        "ptx_cases_reexecuted": builds["ptx_cases"] if assembly else None,
        "first_triplets": len(offers) * 103,
        "regenerated_triplets": len(offers) * REPS * 103 if regenerate else None,
        "independent_gate_integrals": confirmed,
        "verified_original_wins": stable,
        "physical_gpu_hours": None,
        "action": "keep",
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--traces", type=Path, default=TRACES)
    cli.add_argument("--results", type=Path, default=ROOT / "results/stability")
    cli.add_argument("--regenerate", action="store_true")
    cli.add_argument("--assembly", action="store_true")
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    report = reader(
        args.traces, args.results, regenerate=args.regenerate, assembly=args.assembly
    )
    if args.out:
        save(args.out, report)
    print(report)
