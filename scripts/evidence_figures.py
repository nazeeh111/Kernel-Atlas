"""Generate the cross-vendor tables and paired interval chart from raw reports."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.figures import END, dot, finish, picture, rule, text, write

ROOT = Path(__file__).resolve().parents[1]
MODES = ("familiar", "withheld")


def estimates(data):
    methods = [
        ("source", "Source mean"),
        ("hardware", "Hardware weights"),
        ("fixed", "Fixed probes"),
        ("probes", "Variance probes"),
        ("shuffled", "Reassigned probes"),
    ]
    yield r"\begingroup\small\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrr@{}}\toprule"
    yield r" & \multicolumn{3}{c}{Familiar} & \multicolumn{3}{c}{Timings withheld}\\"
    yield r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}"
    yield r"Estimator & MAE & Best (\%) & Harm & MAE & Best (\%) & Harm\\\midrule"
    for method, name in methods:
        row = [name]
        for mode in MODES:
            block = data["prediction"][mode]
            e = block["estimates"][method]
            if block["profiles_with_anchor"] != 65:
                raise ValueError("incomplete errors")
            row.extend(
                [
                    f"{e['error']:.5f}",
                    f"{100 * e['top_fraction']:.2f}",
                    str(e["harmful"]),
                ]
            )
        yield " & ".join(row) + END
    yield r"\bottomrule\end{tabular*}\endgroup"


def budgets(rows):
    data = {(r["regime"], r["policy"], int(r["cap"])): r for r in rows}
    methods = [
        ("scratch", "Scratch"),
        ("grid", "Space filling"),
        ("rank", "Direct ranking"),
        ("source", "Source portfolio"),
        ("hardware", "Hardware portfolio"),
        ("fixed", "Fixed probes"),
        ("probes", "Variance probes"),
        ("stopping", "Early stopping"),
    ]
    yield r"\begingroup\small\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrr@{}}\toprule"
    yield r" & \multicolumn{3}{c}{Familiar} & \multicolumn{3}{c}{Timings withheld}\\"
    yield r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}"
    yield r"Policy & $S_{24}$ & $n_{24}$ & $S_{48}$ & $S_{24}$ & $n_{24}$ & $S_{48}$\\\midrule"
    for method, name in methods:
        row = [name]
        for mode in MODES:
            a, b = (data[mode, method, k] for k in (24, 48))
            if method != "stopping" and int(a["lookups"]) != 65 * 24:
                raise ValueError("budget mismatch")
            row.extend(
                [
                    f"{float(a['speed']):.4f}",
                    a["admissions"],
                    f"{float(b['speed']):.4f}",
                ]
            )
        yield " & ".join(row) + END
    yield r"\bottomrule\end{tabular*}\endgroup"


def interval_chart(report):
    yield picture(443, 143)
    x0, unit = 246, 10.0
    for value in range(-10, 11, 5):
        x = x0 + unit * value
        yield rule(x, 14, 0.7, 108, "rulegray" if value else "cool")
        yield text(x, 6, rf"\({value:+d}\)" if value else "0", "c", "cool")
    yield text(0, 136, r"\textbf{Local trial comparison}")
    yield text(x0, 136, r"\textbf{Change in suite speed (\%)}", "c")
    yield text(442, 136, r"\textbf{Estimate}", "r")
    yield rule(0, 128, 443, 0.6)
    for k, mode in enumerate(MODES):
        data = report[mode]["opportunity"]
        y = 118 - 57 * k
        yield text(
            0, y, r"\textbf{Familiar}" if k == 0 else r"\textbf{Timings withheld}"
        )
        for j, (key, name) in enumerate(
            [
                ("two_local_each", r"Probes, 2 vs.\ direct, 2"),
                ("next_direct_trial", r"Direct, 3 vs.\ direct, 2"),
                ("equal_lookups", r"Probes, 2 vs.\ direct, 3"),
            ]
        ):
            row = data[key]
            a, b = [(v - 1) * 100 for v in row["ratio_interval"]]
            v = (row["speed_ratio"] - 1) * 100
            col = "petrol" if a > 0 else "rust" if b < 0 else "cool"
            if not -10 < a <= v <= b < 10:
                raise ValueError("chart range")
            center = y - 13 * (j + 1)
            yield text(10, center, name)
            yield rule(x0 + a * unit, center - 0.6, (b - a) * unit, 1.2, col)
            for z in (a, b):
                yield rule(x0 + z * unit - 0.45, center - 2.5, 0.9, 5, col)
            yield dot(x0 + v * unit, center, 4, col)
            yield text(442, center, rf"\({v:+.2f}\%\)", "r", col)
        p, b, d = [
            data[name]["speed_ratio"]
            for name in ("two_local_each", "next_direct_trial", "equal_lookups")
        ]
        if not math.isclose(p / b, d, rel_tol=1e-12):
            raise ValueError("lost local trial accounting")


def out_of_family(data):
    values = data["prediction"]["per_implementation"]
    by_name = [
        ("Xdot", "Dot product"),
        ("XdotEpilogue", "Dot epilogue"),
        ("TransposePadMatrix", "Padded transpose"),
        ("Xgemv", "Matrix--vector"),
        ("XgemvFastRot", "Rotated matrix--vector"),
    ]
    yield r"\begingroup\small\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrr@{}}\toprule"
    yield r"Implementation & Source & Hardware & Fixed & Probes & Swapped & $\Delta$\\\midrule"

    def line(name, x):
        numbers = [x[k] for k in ("source", "hardware", "fixed", "probes", "shuffled")]
        return (
            " & ".join(
                [
                    name,
                    *[f"{v:.4f}" for v in numbers],
                    rf"\({x['probes'] - x['hardware']:+.4f}\)",
                ]
            )
            + END
        )

    for i, (key, name) in enumerate(by_name):
        if i == 2:
            yield r"\addlinespace[3pt]"
        yield line(name, values[key]["mae"])
    yield r"\midrule"
    for family, name in (("dot", "Reduction mean"), ("related", "Related mean")):
        means = {
            k: r["mae"]
            for k, r in data["prediction"]["families"][family]["methods"].items()
        }
        yield line(r"\textbf{" + name + "}", means)
    yield r"\bottomrule\end{tabular*}\endgroup"


def sensitivity(data):
    yield r"\begingroup\small\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrr@{}}\toprule"
    yield r"Stratum & Control & $f=1$ & $1.05$ & $1.10$ & $1.25$ & Crossing\\\midrule"
    for i, (name, label) in enumerate(
        (
            ("familiar", "Familiar"),
            ("withheld", "Timings withheld"),
            ("dot", "Reduction"),
            ("related", "Related variants"),
        )
    ):
        row = data["results"][name]
        bound = row["bracket"]
        losses = row["worst_unrounded_mae"]
        if i == 2:
            yield r"\addlinespace[3pt]"
        threshold = "Already worse"
        control = min(row["methods"].values())
        if bound["status"] == "bracketed":
            if not bound["safe_loss"] < control < bound["adverse_loss"]:
                raise ValueError("invalid bracket")
            threshold = f"{1 + (bound['safe_ppm'] + bound['adverse_ppm']) / 2e6:.4f}"
        yield (
            " & ".join(
                [
                    label,
                    f"{control:.4f}",
                    *[f"{losses[k]:.4f}" for k in ("1.0", "1.05", "1.1", "1.25")],
                    threshold,
                ]
            )
            + END
        )
    yield r"\bottomrule\end{tabular*}\endgroup"


def matched_points(data):
    points = data["pools"]
    yield r"\begingroup\small\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lllrrrrrr@{}}\toprule"
    yield r"Pool & Transfer cap & Reference cap & $S$ & $C$ & $G$ & $N$ & $J$ & $J$, tokens saved\\\midrule"
    for key, left, right in (
        ("agents_matched", "Selected", "Equal"),
        ("agents_16", "Selected", "16"),
        ("agents_any", "Selected", "Best"),
        ("agents_both4", "4", "4"),
        ("agents_both8", "8", "8"),
        ("agents_both16", "16", "16"),
        ("expanded_matched", "Selected", "Equal"),
        ("expanded_16", "Selected", "16"),
        ("expanded_any", "Selected", "Best"),
    ):
        if key in ("agents_both4", "expanded_matched"):
            yield r"\addlinespace[3pt]"
        row = points[key]
        if (
            row["met"]["joint"]
            != row["positive_token_saving_passes"] + row["joint_zero_price_tokens"]
        ):
            raise ValueError("zero-price accounting")
        cap = "Expanded" if key.startswith("expanded") else "Agents"
        yield (
            " & ".join(
                [
                    cap,
                    left,
                    right,
                    *[
                        str(row["met"][m])
                        for m in (
                            "speed",
                            "coverage",
                            "half_time",
                            "half_tokens",
                            "joint",
                        )
                    ],
                    str(row["positive_token_saving_passes"]),
                ]
            )
            + END
        )
    yield r"\bottomrule\end{tabular*}\endgroup"


def duration_prices(data):
    if data["worker_hours"] is not None or data["paired_scenarios"] != 453:
        raise ValueError("wrong duration-price sample")
    yield r"\begingroup\small\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrrr@{}}\toprule"
    yield r"Regime & Cap & Profiles & $A/E$ & $R(0)$ & $R(1)$ & Half & Both\\\midrule"
    for mode, label in zip(
        (*MODES, "additional"), ("Familiar", "Withheld", "Additional"), strict=True
    ):
        for cap in [16] if mode == "additional" else [12, 24, 48]:
            row = data["groups"][f"{mode}-{cap}"]
            base = row["overhead_in_mean_incumbents"]
            cols = [
                label,
                str(cap),
                str(row["profiles"]),
                f"{row['median_anchor_over_displaced']:.3f}",
            ]
            cols += [f"{base[k]['median_price_ratio']:.3f}" for k in ("0", "1")]
            cols += [
                str(base["0"][k]) for k in ("half", "half_with_speed_and_admissions")
            ]
            yield " & ".join(cols) + END
    yield r"\bottomrule\end{tabular*}\endgroup"


def repeat_chart(rows):
    """Show all four timing comparisons for each of the original joint passes."""
    if len(rows) != 92:
        raise ValueError("incomplete recheck report")
    draws = {}
    wins = {}
    for row in rows:
        profile = row["profile"]
        seed = row["seed"]
        order = draws.setdefault(profile, [])
        if seed not in order:
            order.append(seed)
        if row["was_passed"] != "True":
            continue
        label = profile + r" \#" + str(order.index(seed) + 1)
        group = wins.setdefault(label, {})
        key = (row["clocks"], row["reference"])
        if key in group or int(row["repeats"]) != 2048:
            raise ValueError("unexpected timing block")
        group[key] = int(row["joint"])
    if len(wins) != 3 or any(len(v) != 4 for v in wins.values()):
        raise ValueError("different original pass count")
    yield picture(440, 131)
    yield text(0, 124, r"\textbf{Simulation}")
    yield text(90, 124, r"\textbf{Timing}")
    for x, title in ((136, "Original reference"), (293, "Fastest on repeat")):
        yield text(x, 124, r"\textbf{" + title + "}")
        for pos in (0, 50, 100):
            start = x + 1.13 * pos
            yield text(start, 7, rf"{pos}\%", "c", "cool")
            yield rule(start, 15, 0.45, 99)
    for i, (label, group) in enumerate(wins.items()):
        y = 99 - 33 * i
        yield text(0, y, label)
        for mode, color, adj in (("shared", "petrol", 6), ("separate", "rust", -6)):
            yield text(90, y + adj, mode.capitalize(), "l", color)
            for x, run in ((136, "fixed"), (293, "reselected")):
                value = group[mode, run]
                if not 0 <= value <= 2048:
                    raise ValueError("rechecks outside sample")
                if value:
                    yield rule(x, y + adj - 3, 113 * value / 2048, 6, color)
                yield text(x + 144, y + adj, f"{value:,}", "r")
    yield finish()


def repeat_counts(study):
    yield r"\begingroup\small\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrrrr@{}}\toprule"
    yield r"Timing & Reference & Mean & Middle 95\% & Retained & Same plan & Changed \\"
    yield r"\midrule"
    for i, measure in enumerate(("shared", "separate")):
        if i:
            yield r"\addlinespace[3pt]"
        for selection in ("fixed", "reselected"):
            view = study["by_condition"][measure + "_" + selection]
            equal = view["identical_on_pass"]
            joint = view["joint"]
            same = rf"{100 * equal / joint:.1f}\%" if joint else "---"
            change = view["changed_reference"]
            cells = [
                measure.capitalize(),
                "Original" if selection == "fixed" else "Reselected",
                f"{view['mean_joint']:.2f}",
                rf"\([{view['low']:g}, {view['high']:g}]\)",
                f"{view['from_original_passes']:.2f}",
                same,
                "---" if selection == "fixed" else rf"{100 * change:.1f}\%",
            ]
            yield " & ".join(cells) + END
    yield r"\bottomrule\end{tabular*}\endgroup"


def host_comparison(history):
    """Paired summaries for the same application and code in three clean builds."""
    refs = {"accelerate": "Accelerate", "compiled": "Compiled", "fused": "Fused"}
    if history["optimized_builds"] != 6 or history["gpu_action"] != "keep":
        raise ValueError("incomplete host replication")
    yield r"\begingroup\small\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrrrr@{}}\toprule"
    yield r"Revision & Fastest & Ref.\ (ms) & Gen.\ (ms) & Ratio & 95\% interval & Gains \\"
    yield r"\midrule"
    for run in history["series"]:
        if run["rounds"] != 82 or run["resamples"] != 2000:
            raise ValueError("missing host measurements")
        lo, hi = run["block5_interval"]
        yield (
            " & ".join(
                [
                    r"\texttt{" + run["graph_revision"][:7] + "}",
                    refs[run["graph_reference"]],
                    f"{run['incumbent_us'] / 1000:.2f}",
                    f"{run['generated_us'] / 1000:.2f}",
                    f"{run['ratio']:.3f}",
                    rf"\([{lo:.3f}, {hi:.3f}]\)",
                    str(run["positive_resamples"]),
                ]
            )
            + END
        )
    yield r"\bottomrule\end{tabular*}\endgroup"


def main(folder):
    folder.mkdir(exist_ok=True, parents=True)
    root = ROOT / "results"
    data = json.loads((root / "portability/summary.json").read_bytes())
    report = json.loads((root / "attribution/attribution.json").read_bytes())
    if (
        data["devices"] != 65
        or data["settings"] != 25220
        or data["failed"]
        or data["savings_verified"]
    ):
        raise ValueError("study coverage")
    with (root / "portability/points.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    newer = json.loads((root / "unseen/summary.json").read_bytes())
    if (
        newer["profiles"] != 63
        or newer["values"] != 4410
        or newer["prediction"]["missing"]
    ):
        raise ValueError("unconfirmed operator study")
    repeats = json.loads((root / "stability/summary.json").read_bytes())
    with (root / "stability/comparisons.csv").open(newline="") as stream:
        comparisons = list(csv.DictReader(stream))
    write(folder / "repeat-chart.tex", repeat_chart(comparisons))
    write(folder / "repeat-counts.tex", repeat_counts(repeats))
    history = json.loads((root / "diagnostics/host-series.json").read_bytes())
    write(folder / "host.tex", host_comparison(history))
    write(folder / "operators.tex", out_of_family(newer))
    audit = json.loads((root / "precision/calibration.json").read_bytes())
    write(folder / "precision.tex", sensitivity(audit))
    checkpoints = json.loads((root / "diagnostics/checkpoints.json").read_bytes())
    write(folder / "matched.tex", matched_points(checkpoints))
    prices = json.loads((root / "diagnostics/duration.json").read_bytes())
    write(folder / "duration.tex", duration_prices(prices))
    write(folder / "prediction.tex", estimates(data))
    write(folder / "opportunity.tex", [*interval_chart(report), finish()])
    write(folder / "purchases.tex", budgets(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "paper/generated")
    main(parser.parse_args().out)
