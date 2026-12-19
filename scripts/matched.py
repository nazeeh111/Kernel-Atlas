"""Verify matched checkpoints directly from the priced points CSV.

The same metadata, time, token count, speed and admission count always come
from one comparator row. No search implementation or saved verdict is needed
to compute the joint conditions here.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AGENTS = {"minimal", "evolution", "portfolio", "oe_database"}
TUNING = {"scratch", "gp", "autotune", "kt_mls"}
OTHERS = {"forced", "fixed", "specs"}


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def rows(path):
    out = defaultdict(dict)
    for d in read(path):
        if d["archive"] != "available":
            continue
        name = d["policy"]
        s, t, n, a = (
            float(d["speed"]),
            float(d["gpu_seconds"]),
            int(d["tokens"]),
            int(d["admissions"]),
        )
        if (
            not math.isfinite(s)
            or not math.isfinite(t)
            or min(s, t) <= 0
            or n < 0
            or not 0 <= a <= 24
            or float(d["coverage"]) != a / 24
            or d["cap"] not in {"4", "8", "16"}
            or d["chosen"] not in {"True", "False"}
        ):
            raise ValueError("invalid point")
        entry = {
            "profile": d["profile"],
            "seed": d["seed"],
            "policy": name,
            "cap": int(d["cap"]),
            "S": s,
            "G": t,
            "N": n,
            "A": a,
            "chosen": d["chosen"] == "True",
        }
        b = out[d["profile"], d["seed"]]
        k = f"{name}-{d['cap']}"
        if k in b:
            raise ValueError("duplicate point")
        b[k] = entry
    if len(out) != 23 or sum(map(len, out.values())) != 1026:
        raise ValueError("expected all checkpoint data")
    return out


def compare(a, b):
    if (a["profile"], a["seed"]) != (b["profile"], b["seed"]) or a["policy"] == b[
        "policy"
    ]:
        raise ValueError("different scenario or self-comparison")
    checks = {
        "speed": a["S"] >= b["S"],
        "admissions": a["A"] >= b["A"],
        "half_time": 2 * a["G"] <= b["G"],
        "half_tokens": 2 * a["N"] <= b["N"],
    }
    return {
        "profile": a["profile"],
        "seed": a["seed"],
        "selected": a["policy"],
        "selected_cap": a["cap"],
        "reference": b["policy"],
        "reference_cap": b["cap"],
        "policy_as_run": a["chosen"],
        "selected_speed": a["S"],
        "reference_speed": b["S"],
        "selected_admissions": a["A"],
        "reference_admissions": b["A"],
        "selected_worker_s": a["G"],
        "reference_worker_s": b["G"],
        "selected_tokens": a["N"],
        "reference_tokens": b["N"],
        **checks,
        "joint": all(checks.values()),
        "joint_with_positive_token_saving": all(checks.values()) and b["N"] > 0,
    }


def strongest(candidates):
    return max(candidates, key=lambda r: (r["S"], r["A"], -r["G"]))


def counts(group):
    return {
        "draws": len(group),
        **{
            k: sum(r[k] for r in group)
            for k in (
                "speed",
                "admissions",
                "half_time",
                "half_tokens",
                "joint",
                "joint_with_positive_token_saving",
            )
        },
    }


def analyze(path, selection):
    chosen = defaultdict(list)
    comparisons = []
    for points in rows(path).values():
        (selected,) = [v for v in points.values() if v["chosen"]]
        for k in (4, 8, 16):
            a = points[selected["policy"] + "-" + str(k)]
            rivals = [
                v
                for v in points.values()
                if v["cap"] == k and v["policy"] in AGENTS | TUNING | OTHERS
            ]
            best = strongest([v for v in rivals if v["policy"] in AGENTS])
            for b in rivals:
                r = compare(a, b)
                comparisons.append(dict(r, fastest_metered=b == best))
        for tag, pool in (("agents", AGENTS), ("expanded", AGENTS | TUNING)):
            for rule in ("matched", "16", "any", "both4", "both8", "both16"):
                a = (
                    points[selected["policy"] + "-" + rule[4:]]
                    if rule.startswith("both")
                    else selected
                )
                cap = 16 if rule == "16" else a["cap"]
                same = [
                    v
                    for v in points.values()
                    if v["policy"] in pool and (rule == "any" or v["cap"] == cap)
                ]
                b = strongest(same)
                chosen[tag + "_" + rule].append(compare(a, b))
    digests = {}
    for r in read(selection):
        k = (r["pool"], r["profile"], r["seed"])
        if k in digests:
            raise ValueError("duplicate selection record")
        digests[k] = r
    for key, group in chosen.items():
        for r in group:
            logged = digests.pop((key, r["profile"], r["seed"]))
            if logged["matched_cap"] != str(r["selected_cap"] == r["reference_cap"]):
                raise ValueError("wrong checkpoint label")
            for side in ("selected", "reference"):
                if (
                    r[side] + "-" + str(r[side + "_cap"]) != logged[side]
                    or int(logged[side + "_cap"]) != r[side + "_cap"]
                    or float(logged[side + "_speed"]) != r[side + "_speed"]
                    or int(logged[side + "_count"]) != r[side + "_admissions"]
                ):
                    raise ValueError("different chosen point")
            if (
                float(logged["speed_ratio"]) != r["selected_speed"] / r["reference_speed"]
                or int(logged["admission_gap"])
                != r["selected_admissions"] - r["reference_admissions"]
            ):
                raise ValueError("wrong comparison")
            for original, field in (
                ("speed", "speed"),
                ("admissions", "coverage"),
                ("half_time", "half_time"),
                ("half_tokens", "half_tokens"),
                ("joint", "joint"),
                ("joint_with_positive_token_saving", "joint_positive_token_saving"),
            ):
                if logged[field] != str(r[original]):
                    raise ValueError("different strict verdict")
            if any(
                float(logged[k]) != r[y]
                for k, y in (
                    ("model_tokens", "selected_tokens"),
                    ("reference_tokens", "reference_tokens"),
                    ("suite_worker_s", "selected_worker_s"),
                    ("reference_worker_s", "reference_worker_s"),
                )
            ):
                raise ValueError("wrong price")
    if digests or len(comparisons) != len(
        {
            (r["profile"], r["seed"], r["reference"], r["reference_cap"])
            for r in comparisons
        }
    ):
        raise ValueError("unreconciled comparisons")
    same = chosen["agents_matched"]
    if any(
        r["selected_cap"] != r["reference_cap"] or not r["reference_tokens"]
        for r in same
    ):
        raise ValueError("reference eligibility")
    groups = sorted({r["reference"] for r in comparisons})
    totals = {
        "pool_comparisons": sum(map(len, chosen.values())),
        "same_cap_comparisons": len(comparisons),
        "pools": {k: counts(v) for k, v in chosen.items()},
        "matched_by_profile": {
            k: counts([r for r in same if r["profile"] == k])
            for k in sorted({r["profile"] for r in same})
        },
        "matched_by_reference": {
            k: counts(
                [r for r in comparisons if r["reference"] == k and r["policy_as_run"]]
            )
            for k in groups
        },
        "scope": "retrospective selection on existing simulated draws, no physical claim",
    }
    return totals, comparisons, same


def write(path, data):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--selections", type=Path, default=ROOT / "results/diagnostics/checkpoints.csv"
    )
    args = p.parse_args()
    totals, pairs, same = analyze(
        ROOT / "results/frontiers/points.csv", args.selections
    )
    args.out.mkdir(exist_ok=True, parents=True)
    write(args.out / "matched-all.csv", pairs)
    write(args.out / "matched-agents.csv", same)
    (args.out / "matched.json").write_text(
        json.dumps(totals, indent=2, sort_keys=True) + "\n"
    )
    print(
        len(pairs),
        "matched controls,",
        totals["pool_comparisons"],
        "checked selections",
    )
    print(totals["pools"]["agents_matched"])
