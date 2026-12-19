"""Make the additional figures and comparison tables directly from the reports."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from atlas.checks import equivalent
from atlas.core import ROOT, read
from atlas.metrics import joint
from scripts.figures import END, finish, num, picture, rule, text, write

AGENTS = {
    "minimal": "Minimal",
    "evolution": "Evolution",
    "portfolio": "Portfolio",
    "oe_database": "Population",
}
ARCHIVE = {
    "RTX_3060_laptop": "Laptop source only",
    "RTX_3090": "Desktop source only",
    "source": "Equal weights",
    "specs": "Hardware weights",
    "fixed": "Fixed calibration",
    "greedy": "Greedy calibration",
}


def repeats(data):
    rows = data["seeds"]
    if len(rows) != 12:
        raise ValueError("missing draw")
    changes = [100 * (r["atlas_speed"] / r["reference_speed"] - 1) for r in rows]
    extent = max(0.2, math.ceil(max(map(abs, changes)) * 5) / 5)
    width, zero = 94, 154
    yield picture(443, 171)
    for x, label, anchor in (
        (0, "Search", "l"),
        (zero, r"Speed change (\%)", "c"),
        (294, r"$\Delta$ admitted", "c"),
        (361, "Time ratio", "c"),
        (423, "All four", "c"),
    ):
        yield text(x, 165, r"\textbf{" + label + "}", anchor)
    for i in (-1, -0.5, 0, 0.5, 1):
        x = zero + i * width
        yield rule(x, 13, 0.65, 141, "cool" if i == 0 else "rulegray")
        value = i * extent
        yield text(x, 5, "0" if i == 0 else rf"\({value:+.1f}\)", "c", "cool")
    yield rule(0, 141, 443, 0.55)
    for i, (row, diff) in enumerate(zip(rows, changes, strict=True)):
        y = 148 - i * 11.3 - (2 if i else 0)
        color = "petrol" if diff >= 0 else "rust"
        yield text(0, y, "Original" if i == 0 else f"Draw {i}")
        dx = diff * width / extent
        yield rule(min(zero, zero + dx), y - 2, max(0.2, abs(dx)), 4, color)
        n = row["atlas_accepted"] - row["reference_accepted"]
        cost = row["atlas_gpu_seconds"] / row["reference_gpu_seconds"]
        passed = (
            diff >= 0
            and n >= 0
            and cost <= 0.5
            and 2 * row["atlas_tokens"] <= row["reference_tokens"]
        )
        equivalent(passed, row["pass"])
        yield text(294, y, rf"\({n:+d}\)" if n else "0", "c", "rust" if n < 0 else "ink")
        yield text(361, y, num(cost, 3), "c")
        yield text(423, y, "Yes" if passed else "No", "c", "petrol" if passed else "rust")
    yield finish()


def turing(data):
    groups = {(r["condition"], r["method"]): r for r in data["groups"] if r["family"] == "all"}
    if data["checks"] != {"reimported": 9, "replayed_folds": 96} or data["admissions"]:
        raise ValueError("incomplete forecast report")
    yield r"\begingroup\small\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrr@{}}\toprule"
    yield r"&\multicolumn{2}{c}{Familiar operator} &\multicolumn{2}{c}{Withheld operator} & Probes\\"
    yield r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}"
    yield r"Estimator & MAE & Rank corr. & MAE & Rank corr. & per fold\\\midrule"
    for mode, label in ARCHIVE.items():
        a, b = [groups[key, mode] for key in ("familiar", "withheld")]
        if a["eligible"] != b["eligible"] or a["folds"] != 48 or a["probes"] != b["probes"]:
            raise ValueError("different denominators")
        yield (
            " & ".join(
                [
                    label,
                    num(a["mae"], 5),
                    num(a["spearman"], 3),
                    num(b["mae"], 5),
                    num(b["spearman"], 3),
                    str(a["probes"] // a["folds"]),
                ]
            )
            + END
        )
    yield r"\bottomrule\end{tabular*}\endgroup"


def comparison(row, proposal):
    if proposal == "allocation":
        a = row["allocation"]
        tests = row["comparison"]
    else:
        a = row["policy"]
        tests = row["comparisons"]
    agents = row["agents"]
    if agents.keys() != AGENTS.keys() or a["policy"] != proposal:
        raise ValueError("unexpected agent cohort")
    for name, b in agents.items():
        if b["policy"] != name or b["checkpoint"] != 16:
            raise ValueError("wrong control")
        equivalent(joint(a, b), tests[name]["marginal"])
    fastest = max(
        AGENTS, key=lambda k: (agents[k]["speed"], agents[k]["accepted"], -agents[k]["gpu_seconds"])
    )
    return a, agents[fastest], sum(tests[k]["marginal"]["pass"] for k in AGENTS)


def control_table(data, *, ada):
    group = data["episodes"]
    if len(group) != (3 if ada else 8):
        raise ValueError("missing draw")
    yield r"\begingroup\footnotesize\setlength{\tabcolsep}{2pt}"
    yield r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrlrrrrr@{}}\toprule"
    yield r"&\multicolumn{3}{c}{Transfer} & \multicolumn{5}{c}{Fastest model control} & Joint\\"
    yield r"\cmidrule(lr){2-4}\cmidrule(lr){5-9}"
    yield r"Draw & $S$ & $n$ & $G$ & Agent & $S$ & $n$ & $G$ & $N$ & passes\\\midrule"
    counts = {}
    for r in group:
        a, b, total = comparison(r, "allocation" if ada else "budgeted")
        profile = "Ada" if ada else {"B200": "B200", "RTXPRO6000SE": "Pro"}[r["device"]]
        if profile not in counts and counts:
            yield r"\midrule"
        counts[profile] = counts.get(profile, 0) + 1
        if a["tokens"] or a["checkpoint"] != (8 if ada else 16):
            raise ValueError("incorrect transfer point")
        fields = [
            f"{profile} {counts[profile]}",
            num(a["speed"], 5),
            str(a["accepted"]),
            num(a["gpu_seconds"], 1),
            AGENTS[b["policy"]],
            num(b["speed"], 5),
            str(b["accepted"]),
            num(b["gpu_seconds"], 1),
            str(b["tokens"]),
            f"{total}/4",
        ]
        yield " & ".join(fields) + END
    yield r"\bottomrule\end{tabular*}\endgroup"


def build(out, parts, adaptive):
    out.mkdir(exist_ok=True, parents=True)
    if "repeats" in parts:
        write(out / "repeats.tex", repeats(read(adaptive / "adaptive.json")))
    if "replication" in parts:
        write(out / "replication.tex", turing(read(ROOT / "results/replication/report.json")))
    for name in ("ada", "challenge"):
        if name in parts:
            data = read(ROOT / "results" / name / "study.json")
            write(out / (name + ".tex"), control_table(data, ada=name == "ada"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    parts = ("repeats", "replication", "ada", "challenge")
    p.add_argument("--out", type=Path, default=ROOT / "paper/generated")
    p.add_argument("--only", nargs="+", choices=parts, default=parts)
    p.add_argument("--adaptive", type=Path, default=ROOT / "results/adaptive")
    args = p.parse_args()
    build(args.out, args.only, args.adaptive)
