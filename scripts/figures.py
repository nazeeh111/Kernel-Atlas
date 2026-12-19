"""Typeset charts and tables from analysis JSON using plain LaTeX primitives."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from atlas.archive import load_panel
from atlas.core import ROOT
from followup.audit import preceding_feedback

NAMES = {
    "atlas": "Transfer policy",
    "atlas_no_model": "Without model",
    "atlas_full": "Without stopping",
    "atlas_sparse": "Without model or layout check",
    "minimal": "Minimal prompt",
    "portfolio": "Portfolio",
    "evolution": "Evolution",
    "scratch": "Random scratch",
    "gp": "Scratch GP",
    "autotune": "Ordered grid",
    "forced": "Forced reuse",
    "specs": "Descriptors only",
    "fixed": "Fixed probes",
    "extrapolate": "Always extrapolate",
}
FAMILIES = {
    "gemm": "GEMM",
    "distance": "Distance",
    "axpby": "AXPBY",
    "transpose": "Transpose",
    "bias_relu": "Bias + ReLU",
    "silu_gate": "SiLU gate",
    "convolution": "Convolution",
    "dedispersion": "Dedispersion",
    "hotspot": "Hotspot",
}
END = r"\\"
SIM_ORDER = (
    "scratch",
    "autotune",
    "gp",
    "minimal",
    "portfolio",
    "evolution",
    "forced",
    "fixed",
    "specs",
    "atlas_sparse",
    "atlas_no_model",
    "atlas_full",
    "atlas",
)


def write(path, lines):
    path.write_text("\n".join(lines) + "\n")


def num(v, places=3):
    if v is None:
        return "---"
    return f"{v:.{places}f}"


def sim_table(result):
    pairs = {(r["policy"], r["checkpoint"]): r for r in result["all_points"]}
    ref = result["reference"]["policy"]
    yield r"\begingroup\small\setlength{\tabcolsep}{2pt}"
    yield r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrrr@{}}\toprule"
    yield r"& \multicolumn{3}{c}{Suite speed $S$} & \multicolumn{4}{c}{At eight attempts per task}\\"
    yield r"\cmidrule(lr){2-4}\cmidrule(l){5-8}"
    yield r"Search policy & 4 & 8 & 16 & Accept & \shortstack{Modeled\\worker-seconds} & Tokens & Fails\\\midrule"
    for mode in SIM_ORDER:
        if (mode, 8) not in pairs:
            continue
        if mode in ("minimal", "forced", "atlas_sparse", "atlas"):
            yield r"\addlinespace[2pt]"
        rec = pairs[mode, 8]
        label = NAMES[mode]
        if mode == "atlas":
            label = r"\textbf{Transfer policy}"
        if mode == ref:
            label += r"$^{\dagger}$"
        values = [label] + [num(pairs[mode, c]["speed"], 4) for c in (4, 8, 16)]
        values.extend(
            [
                str(rec["accepted"]),
                num(rec["gpu_seconds"], 1),
                str(rec["tokens"]),
                str(rec["failed"]),
            ]
        )
        yield " & ".join(values) + END
    yield r"\bottomrule\end{tabular*}\endgroup"


def archive_table(result):
    pairs = {(r["policy"], r["checkpoint"]): r for r in result["points"]}
    yield r"\begingroup\small\setlength{\tabcolsep}{3pt}"
    yield r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrr@{}}\toprule"
    yield r"&\multicolumn{3}{c}{Replay speed} &\multicolumn{3}{c}{At 16 lookups per task}\\"
    yield r"\cmidrule(lr){2-4}\cmidrule(l){5-7}"
    yield r"Search policy & 8 & 16 & 32 & Selected (\%) & Lookups & Trace-s\\\midrule"
    for mode in (
        "forced",
        "scratch",
        "autotune",
        "gp",
        "specs",
        "fixed",
        "extrapolate",
        "atlas_full",
        "atlas",
    ):
        rec = pairs[mode, 16]
        label = {"autotune": "Space filling", "atlas": r"\textbf{Transfer policy}"}.get(
            mode, NAMES[mode]
        )
        if mode == "atlas":
            yield r"\addlinespace[2pt]"
        yield (
            " & ".join(
                [label]
                + [num(pairs[mode, c]["speed"], 4) for c in (8, 16, 32)]
                + [num(rec["selected"] * 100, 1), num(rec["trials"], 1), num(rec["trace_s"], 1)]
            )
            + END
        )
    yield r"\bottomrule\end{tabular*}\endgroup"


def group_table(scenario):
    a, b = scenario["cohort"]["atlas"], scenario["cohort"]["reference"]
    yield r"\begingroup\small\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrrrr@{}}\toprule"
    yield r"& & \multicolumn{2}{c}{Transfer at 8} & \multicolumn{2}{c}{Reference at 16} & \\"
    yield r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}"
    yield r"Family status & Class & Speed & Accept & Speed & Accept & Trials saved\\\midrule"
    for split in ("familiar", "novel"):
        for group in ("compute", "memory", "fused"):
            key = split + "_" + group
            x, y = a[key], b[key]
            yield (
                " & ".join(
                    [
                        split.capitalize() if group == "compute" else "",
                        group.capitalize(),
                        num(x["speed"]),
                        f"{x['accepted']}/{x['n']}",
                        num(y["speed"]),
                        f"{y['accepted']}/{y['n']}",
                        str(y["attempts"] - x["attempts"]),
                    ]
                )
                + END
            )
    yield r"\bottomrule\end{tabular*}\endgroup"


def put(x, y, obj):
    return rf"\put({x:.2f},{y:.2f}){{{obj}}}"


def text(x, y, t, alignment="l", color="ink"):
    return put(x, y, rf"\makebox(0,0)[{alignment}]{{\color{{{color}}}{t}}}")


def rule(x, y, w, h, color="rulegray"):
    return put(x, y, rf"\color{{{color}}}\rule{{{w:.2f}pt}}{{{h:.2f}pt}}")


def dot(x, y, r, color, fill=True):
    shape = r"\circle*" if fill else r"\circle"
    return put(x, y, rf"\color{{{color}}}{shape}{{{r:.1f}}}")


def picture(width, height):
    return rf"\begingroup\sffamily\fontsize{{8}}{{9}}\selectfont\setlength{{\unitlength}}{{1pt}}\begin{{picture}}({width},{height})"


def finish():
    return r"\end{picture}\endgroup"


def frontier(result):
    reference = result["reference"]
    own = result["primary"]
    points = result["all_points"]
    yield picture(442, 171)
    panels = [
        (
            "A. Search cost",
            "Modeled worker time / reference",
            "Tokens / reference",
            lambda r: r["gpu_seconds"] / reference["gpu_seconds"],
            lambda r: r["tokens"] / reference["tokens"],
        ),
        (
            "B. Quality",
            "Accepted tasks",
            "Suite speed",
            lambda r: r["accepted"],
            lambda r: r["speed"],
        ),
    ]
    for i, (title, xlabel, ylabel, xval, yval) in enumerate(panels):
        x0 = 31 + 223 * i
        y0 = 31
        w, h = 174, 107
        if i == 0:
            xmin, ymin = 0.0, 0.0
            xmax = max(1.12, max(map(xval, points)) * 1.07)
            ymax = max(1.12, max(map(yval, points)) * 1.06)
            xticks = yticks = (0.0, 0.5, 1.0)
        else:
            xmin = 0
            xmax = max(8, 2 * math.ceil((max(map(xval, points)) + 1) / 2))
            ymin = min(1.0, min(map(yval, points))) - 0.002
            step = 0.01 if max(map(yval, points)) < 1.06 else 0.05
            ymax = max(1.04, math.ceil(max(map(yval, points)) / step) * step) + 0.001
            xticks = range(0, int(xmax) + 1, 2 if xmax <= 10 else 4)
            yticks = [1 + i * step for i in range(int((ymax - 1) / step) + 1)]

        def X(v, x0=x0, w=w, xmin=xmin, xmax=xmax):
            return x0 + w * (v - xmin) / (xmax - xmin)

        def Y(v, y0=y0, h=h, ymin=ymin, ymax=ymax):
            return y0 + h * (v - ymin) / (ymax - ymin)

        if i == 0:
            yield rule(x0, y0, X(0.5) - x0, Y(0.5) - y0, "shade")
        else:
            yield rule(
                X(reference["accepted"]),
                Y(reference["speed"]),
                X(xmax) - X(reference["accepted"]),
                Y(ymax) - Y(reference["speed"]),
                "shade",
            )
        for v in xticks:
            yield rule(X(v), y0, 0.35, h)
            yield text(X(v), y0 - 9, f"{v:g}", "c", "cool")
        for v in yticks:
            yield rule(x0, Y(v), w, 0.35)
            yield text(x0 - 6, Y(v), f"{v:g}" if not i else f"{v:.2f}", "r", "cool")
        yield rule(x0, y0, w, 0.65, "cool")
        yield rule(x0, y0, 0.65, h, "cool")
        yield text(x0 - 24, 164, rf"\bfseries {title}")
        yield text(x0, 147, ylabel, "l", "cool")
        yield text(x0 + w / 2, 7, xlabel, "c", "cool")
        for rec in points:
            yield dot(X(xval(rec)), Y(yval(rec)), 3.6, "cool", rec["pareto"])
        yield dot(X(xval(own)), Y(yval(own)), 5.4, "petrol")
        yield dot(X(xval(reference)), Y(yval(reference)), 9, "rust", False)
    yield finish()


def delta_chart(result, archive):
    yield picture(442, 138)
    for i, src in enumerate([result, archive]):
        x0 = 2 + 223 * i
        title = "A. Simulated suite" if i == 0 else "B. Measured-table replay"
        yield text(x0, 130, rf"\bfseries {title}")
        values = {}
        for key, data in src["forecast"]["tasks"].items():
            if not data["eligible"]:
                continue
            op = key.split("-")[0]
            values.setdefault(op, []).append(data["probes"]["mae"] - data["specs"]["mae"])
        labels = [
            op
            for op in FAMILIES
            if (
                op in ("convolution", "hotspot", "dedispersion", "gemm")
                if i
                else op not in ("convolution", "hotspot", "dedispersion")
            )
        ]
        nums = {op: sum(v) / len(v) for op, v in values.items()}
        ceiling = max(0.0001, max(map(abs, nums.values()), default=0)) * 1.04
        zero = x0 + 119
        yield text(zero - 25, 115, "Lower error", "c", "petrol")
        yield text(zero + 25, 115, "Higher error", "c", "rust")
        for j, op in enumerate(labels):
            y = 99 - 15 * j
            yield text(x0, y, FAMILIES[op])
            v = nums.get(op)
            if v is None:
                yield text(x0 + 207, y, "n/a", "r")
                continue
            length = abs(v) * 47 / ceiling
            color = "petrol" if v <= 0 else "rust"
            yield rule(zero - length if v < 0 else zero, y - 3.1, max(0.12, length), 6.2, color)
            yield text(x0 + 207, y, rf"\({v:+.4f}\)", "r")
        bottom = 99 - 15 * (len(labels) - 1) - 6
        yield rule(zero, bottom, 0.6, 106 - bottom, "cool")
        row = src["forecast"]["probes_minus_specs"]
        if row["ci"]:
            lo, hi = row["ci"]
            summary = rf"Mean \({row['delta']:+.4f}\) \quad 95\% CI \([{lo:+.4f}, {hi:+.4f}]\)"
        else:
            summary = "Aggregate unavailable"
        yield text(x0, 8, summary, "l", "cool")
    yield finish()


def budget_table(scene):
    a, b = scene["primary"], scene["reference"]
    yield r"\begingroup\small\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrr@{}}\toprule"
    yield r"Allocation & Transfer & Reference & Transfer / reference\\\midrule"

    def row(label, x, y, prec):
        return " & ".join([label, num(x, prec), num(y, prec), num(x / y, 3) if y else "---"]) + END

    yield row("Target worker hours", a["modeled_gpu_hours"], b["modeled_gpu_hours"], 4)
    yield row("Tokens", a["tokens"], b["tokens"], 0)
    yield row("Target seconds per task", a["per_task_s"], b["per_task_s"], 2)
    phase = "test" if scene["target"] == "H100" else "development"

    def first_ready(row, cold=False):
        raw = load_panel(ROOT / "traces" / phase / (row["policy"] + ".json.gz"))
        field = "cold_first_seconds" if cold else "marginal_first_seconds"
        return row[field] + preceding_feedback(raw, row["checkpoint"])

    yield row(
        "First task, assigned share (s)",
        a["marginal_first_seconds"],
        b["marginal_first_seconds"],
        2,
    )
    yield row("First result, archive available (s)", first_ready(a), first_ready(b), 2)
    yield row("First result, including archive (s)", first_ready(a, True), first_ready(b, True), 2)
    for n in ("1", "10", "100"):
        yield row(
            f"Hours per suite, archive used {n}" + (" time" if n == "1" else " times"),
            a["with_archive_s"][n] / 3600,
            b["with_archive_s"][n] / 3600,
            4,
        )
    yield r"\bottomrule\end{tabular*}\endgroup"


def generate(scene, arch, out):
    out.mkdir(exist_ok=True, parents=True)
    for name, rows in (
        ("search", sim_table(scene)),
        ("panel", archive_table(arch)),
        ("groups", group_table(scene)),
        ("budget", budget_table(scene)),
        ("frontier", frontier(scene)),
        ("delta", delta_chart(scene, arch)),
    ):
        write(out / (name + ".tex"), rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("results/test"))
    p.add_argument("--out", type=Path, default=Path("paper/generated"))
    args = p.parse_args()
    generate(
        json.loads((args.data / "scenario.json").read_text()),
        json.loads((args.data / "archive.json").read_text()),
        args.out,
    )
