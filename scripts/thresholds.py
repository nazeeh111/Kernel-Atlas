"""A single simulation scorecard for the paper and repository, keyed by draw."""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
from pathlib import Path
from xml.sax.saxutils import escape

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from atlas.core import ROOT
from scripts import matched
from scripts.figures import finish, picture, rule, text, write

GROUPS = {"H100": 12, "RTX 4090": 3, "B200": 4, "RTX PRO 6000": 4}
AGENTS = {"portfolio": "P", "evolution": "E", "minimal": "M", "oe_database": "O"}
NAMES = (
    "Suite speed",
    "Admissions",
    "Half worker time",
    "Half tokens",
    "All four, warm",
    "All four, cold",
)
FLAGS = ("speed", "coverage", "half_gpu", "half_tokens", "pass")


def collect():
    chosen = {}
    for key, points in matched.rows(ROOT / "results/frontiers/points.csv").items():
        (policy,) = [r for r in points.values() if r["chosen"]]
        control = matched.strongest(
            [
                r
                for r in points.values()
                if r["policy"] in AGENTS and r["cap"] == policy["cap"]
            ]
        )
        chosen[key] = matched.compare(policy, control)
    with (ROOT / "results/frontiers/comparisons.csv").open(newline="") as stream:
        data = [
            r
            for r in csv.DictReader(stream)
            if r["reference_cap"] == r["selected_cap"]
            and r["reference"] == chosen[r["profile"], r["seed"]]["reference"]
            and r["archive"] in ("available", "1")
        ]
    entries = {}
    for r in data:
        k = r["profile"], r["seed"]
        row = entries.setdefault(k, {})
        if r["archive"] in row or int(r["reference_cap"]) != chosen[k]["selected_cap"]:
            raise ValueError("not a unique matched reference")
        flags = [r[w] == "True" for w in FLAGS]
        if any(r[w] not in ("True", "False") for w in FLAGS) or flags[-1] != all(
            flags[:-1]
        ):
            raise ValueError("wrong conjunction")
        if r["archive"] == "available" and flags != [
            chosen[k][field]
            for field in ("speed", "admissions", "half_time", "half_tokens", "joint")
        ]:
            raise ValueError("incorrect matched threshold")
        row[r["archive"]] = (r["reference"], r["selected"], flags)
    panel = {}
    for name, n in GROUPS.items():
        cells = []
        for (p, key), v in entries.items():
            if p != name:
                continue
            a, policy, flags = v["available"]
            c, other, cold = v["1"]
            if (a, policy) != (c, other) or flags[:2] != cold[:2]:
                raise ValueError("changed comparator or score")
            cells.append((key, AGENTS[a], flags + [cold[-1]]))
        if len(cells) != n:
            raise ValueError("wrong group size")
        panel[name] = cells
    if len(entries) != sum(GROUPS.values()):
        raise ValueError("unknown device")
    return panel


def matrix(panel):
    yield picture(442, 147)
    yield text(0, 138, r"\textbf{Simulated profile}")
    yield text(0, 120, "Fastest agent")
    yield text(441, 138, r"\textbf{Passes}", "r")
    yield text(441, 120, "of 23", "r", "cool")
    totals = [0] * len(NAMES)
    x = 103

    def y(k):
        return 100 - 15 * k - (7 if k >= 4 else 0)

    yield rule(0, 111, 442, 0.5)
    yield rule(0, 46, 442, 0.5)
    for profile, cells in panel.items():
        width = 12 * len(cells)
        label = {"RTX 4090": "4090", "RTX PRO 6000": "PRO 6000"}.get(profile, profile)
        yield text(x + width / 2, 138, r"\textbf{" + label + "}", "c")
        yield rule(x + 1, 130, width - 2, 0.75, "cool")
        for _, agent, row in cells:
            yield text(x + 6, 120, agent, "c", "cool")
            for k, passed in enumerate(row):
                totals[k] += passed
                if passed:
                    yield rule(x + 1.5, y(k) - 4.5, 9, 9, "petrol" if k < 4 else "ink")
                else:
                    yield rule(x + 2, y(k) - 0.65, 8, 1.3, "rust")
            x += 12
        x += 7
    for k, name in enumerate(NAMES):
        yield text(0, y(k), name if k < 4 else r"\textbf{" + name + "}")
        yield text(441, y(k), r"\textbf{" + str(totals[k]) + "}", "r")
    yield finish()


BANNER = r"""\documentclass{article}
\usepackage[paperwidth=474pt,paperheight=242pt,margin=16pt]{geometry}
\usepackage[T1]{fontenc}\usepackage{lmodern,xcolor}
\definecolor{ink}{HTML}{182937}
\definecolor{petrol}{HTML}{006C68}
\definecolor{rust}{HTML}{AB411B}
\definecolor{cool}{HTML}{55697E}
\definecolor{rulegray}{HTML}{CCD5DC}
\pagestyle{empty}
\setlength\parindent{0pt}
\begin{document}\sffamily\color{ink}
{\large\bfseries Three of 23 draws met all four targets at equal trial caps}\par
\vspace{2pt}
{\fontsize{8}{9}\selectfont 23 simulated draws\enspace$\cdot$\enspace 24 tasks per draw\enspace$\cdot$\enspace Trial caps of 8 on H100 and RTX 4090, 16 on B200 and PRO 6000.}\par
\vspace{10pt}
\input{scorecard.tex}\par
\vspace{1pt}
{\fontsize{7.7}{9.5}\selectfont
\textbf{Square} = threshold met\qquad\textbf{Dash} = missed
\hfill \textbf{M} Minimal prompt \enspace \textbf{P} Portfolio \enspace \textbf{E} Evolution\par
\vspace{4pt}
Warm uses the existing source archive. Cold pays for construction. Worker time is modeled. Tokens are metered.\par}
\end{document}
"""


def draw(folder, dest):
    folder.mkdir(parents=True, exist_ok=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    folder = folder.resolve()
    (folder / "main.tex").write_text(BANNER)
    write(folder / "scorecard.tex", matrix(collect()))
    cache = folder / "fonts"
    cache.mkdir(exist_ok=True)
    config = folder / "fonts.conf"
    config.write_text(
        "<fontconfig><cachedir>" + escape(str(cache)) + "</cachedir></fontconfig>"
    )
    env = dict(os.environ, FONTCONFIG_FILE=str(config), SOURCE_DATE_EPOCH="1797465600")
    subprocess.run(
        [
            "pdflatex",
            "-no-shell-escape",
            "-interaction=batchmode",
            "-halt-on-error",
            "main.tex",
        ],
        cwd=folder,
        env=env,
        check=True,
        timeout=300,
    )
    log = (folder / "main.log").read_text()
    if "Overfull" in log or "(1 page," not in log:
        raise ValueError("banner bounds")
    subprocess.run(
        [
            "pdftoppm",
            "-png",
            "-scale-to",
            "1800",
            "-singlefile",
            "main.pdf",
            str(dest.resolve().with_suffix("")),
        ],
        cwd=folder,
        env=env,
        check=True,
        timeout=300,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path)
    p.add_argument("--png", type=Path)
    p.add_argument("--work", type=Path, default=ROOT / "scratch/scorecard")
    args = p.parse_args()
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        write(args.out / "scorecard.tex", matrix(collect()))
    if args.png:
        draw(args.work, args.png)
