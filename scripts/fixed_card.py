"""Render the comparison by draw and reconcile every count with the paired report."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from itertools import groupby
from pathlib import Path
from xml.sax.saxutils import escape

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from atlas.core import read
from crossed import frame as f
from crossed import view
from scripts.figures import finish, picture, rule, text, write
from scripts.thresholds import BANNER

NAMES = dict(
    minimal="Minimal prompt",
    portfolio="Portfolio",
    evolution="Evolution",
    oe_database="OpenEvolve adapter",
)
LABELS = (
    "Match suite speed",
    "Match admissions",
    "Half worker time",
    "Half model tokens",
    "All four, warm",
    "All four, cold",
    "All four vs. draw leader",
)
COORDINATES = ("speed", "admissions", "half_time", "half_tokens", "joint")


def calculate(study):
    def verdict(a, b, source):
        x = (
            a["speed"] >= b["speed"],
            a["admitted"] >= b["admitted"],
            2 * (a["worker"] + source) <= b["worker"],
            2 * a["tokens"] <= b["tokens"],
        )
        return (*x, all(x))

    rows = []
    for d in study["draws"]:
        policy = d["points"]["budgeted"]
        fixed = d["points"][study["champion"]]
        fastest = d["points"][d["fastest"]]
        scores = (
            *verdict(policy, fixed, 0),
            verdict(policy, fixed, study["archive"])[-1],
            verdict(policy, fastest, 0)[-1],
        )
        rows.append((d["profile"], d["seed"], scores))
    return rows


def reconcile(study, goals):
    rows = calculate(study)
    totals = [sum(k) for k in zip(*(v for _, _, v in rows), strict=True)]
    fixed = study["champion"]
    expected = [goals["available"]["by_agent"][fixed][k] for k in COORDINATES]
    expected.extend(
        [goals["1"]["by_agent"][fixed]["joint"], goals["available"]["fastest"]["joint"]]
    )
    if totals != expected or tuple((p, s) for p, s, _ in rows) != f.DRAWS:
        raise ValueError("illustration and release counts disagree")
    return rows


def matrix(rows):
    yield picture(442, 158)
    yield text(0, 148, r"\textbf{Simulated profile}")
    yield text(442, 148, r"\textbf{Passes}", "r")
    yield text(442, 132, "of " + str(len(rows)), "r", "cool")
    groups = [(p, list(g)) for p, g in groupby(rows, key=lambda r: r[0])]
    x = 112
    width = (288 - (len(groups) - 1) * 7) / len(rows)
    y = (113, 98, 83, 68, 48, 33, 11)
    totals = [0] * len(y)
    for h in (123, 57, 21):
        yield rule(0, h, 442, 0.5)
    yield text(0, 132, "Draw within profile", "l", "cool")
    for p, group in groups:
        label = {"RTX 4090": "4090", "RTX PRO 6000": "PRO 6000"}.get(p, p)
        yield text(x + len(group) * width / 2, 148, r"\textbf{" + label + "}", "c")
        yield rule(x + 0.5, 140, width * len(group) - 1, 0.5, "cool")
        for i, (_, _, scores) in enumerate(group, 1):
            mid = x + width / 2
            yield text(mid, 132, str(i), "c", "cool")
            for j, passed in enumerate(scores):
                totals[j] += passed
                if passed:
                    yield rule(mid - 4.4, y[j] - 4.4, 8.8, 8.8, "ink" if j >= 4 else "petrol")
                else:
                    yield rule(mid - 3.7, y[j] - 0.65, 7.4, 1.3, "rust")
            x += width
        x += 7
    for i, label in enumerate(LABELS):
        yield text(0, y[i], r"\textbf{" + label + "}" if i in (4, 5) else label)
        yield text(442, y[i], r"\textbf{" + str(totals[i]) + "}", "r")
    yield finish()


def draw(folder, dest, rows, champion):
    folder = folder.resolve()
    folder.mkdir(parents=True, exist_ok=False)
    dest = dest.resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.suffix != ".png" or dest.exists():
        raise ValueError("use a fresh .png destination")
    lead = NAMES[champion]
    heading = BANNER.split(r"\begin{document}")[0].replace("242pt", "276pt")
    body = r"""\begin{document}\sffamily\color{ink}
{\large\bfseries One transfer policy against the fastest fixed agent}\par
\vspace{4pt}
{\fontsize{8.7}{10}\selectfont
\textbf{REFERENCE} at 16 trials per task\enspace$\cdot$\enspace 24 tasks per draw\enspace$\cdot$\enspace Simulated worker time}\par
\vspace{11pt}
\input{grid.tex}\par\vspace{6pt}
{\fontsize{8}{10}\selectfont
\textbf{Square} = target met\qquad\textbf{Dash} = missed\hfill Warm uses the available archive. Cold pays to build it.\par
\vspace{4pt}
The last row compares with the fastest agent on each draw using the available archive.}\par
\end{document}
"""
    (folder / "main.tex").write_text(heading + body.replace("REFERENCE", lead))
    write(folder / "grid.tex", matrix(rows))
    cache = folder / "cache"
    cache.mkdir()
    cfg = folder / "fonts.conf"
    cfg.write_text("<fontconfig><cachedir>" + escape(str(cache)) + "</cachedir></fontconfig>")
    env = dict(os.environ, FONTCONFIG_FILE=str(cfg), SOURCE_DATE_EPOCH="1797638400")
    for command in (
        ["pdflatex", "-no-shell-escape", "-interaction=batchmode", "-halt-on-error", "main.tex"],
        [
            "pdftoppm",
            "-png",
            "-scale-to",
            "1800",
            "-singlefile",
            "main.pdf",
            str(dest.with_suffix("")),
        ],
    ):
        subprocess.run(command, cwd=folder, env=env, check=True, timeout=300)
    log = (folder / "main.log").read_text()
    if "Overfull" in log or "(1 page," not in log or "Missing character" in log:
        raise ValueError("comparison layout")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--png", type=Path, required=True)
    args = parser.parse_args()
    study = view.data()
    results = reconcile(study, read(f.OUT / "summary.json")["goals"])
    draw(args.work, args.png, results, study["champion"])
