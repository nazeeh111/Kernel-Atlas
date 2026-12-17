"""Generate the README chart from the observed comparison. Requires ReportLab."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path
from xml.sax.saxutils import escape

import reportlab
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

ROOT = Path(__file__).resolve().parents[1]
INK = "#142D3D"
MUTED = "#466070"
TEAL = "#006862"
PALE = "#C9EBE3"
BACK = "#F1F5F7"
RULE = "#CDDAE0"
RUST = "#983D1E"
WHITE = "#FFFFFF"


def render(data, path):
    w, h = 866, 330
    fonts = Path(reportlab.__file__).parent / "fonts"
    for name, filename in (("Vera", "Vera.ttf"), ("VeraBold", "VeraBd.ttf")):
        pdfmetrics.registerFont(TTFont(name, str(fonts / filename)))
    pdf = Canvas(str(path), pagesize=(w, h), invariant=1, initialFontName="Vera")
    pdf.setTitle("Transfer decisions and resource use on the H100 simulation")
    pdf.setAuthor("")

    def rect(x, y, width, height, color):
        pdf.setFillColor(HexColor(color))
        pdf.rect(x, h - y - height, width, height, fill=1, stroke=0)

    def label(x, y, text, size=12, tone=INK, style="Vera", align="left"):
        pdf.setFillColor(HexColor(tone))
        pdf.setFont(style, size)
        {"left": pdf.drawString, "right": pdf.drawRightString, "center": pdf.drawCentredString}[
            align
        ](x, h - y, text)

    bold = "VeraBold"
    rect(0, 0, w, h, WHITE)
    rect(0, 0, w, 4, TEAL)
    rect(472, 60, 1, 239, RULE)
    label(20, 29, "KERNEL ATLAS    /    H100 PROFILE SIMULATION", 10.5, TEAL, bold)
    label(
        w - 20, 29, "Trial caps of 8 and 16     /     Archive available", 11, MUTED, "Vera", "right"
    )
    left, right = 20, 496
    label(left, 66, "Which kernels passed?", 19, INK, bold)
    label(right, 66, "Search cost", 19, INK, bold)
    item = data["primary"]
    base = data["reference"]
    label(
        left,
        88,
        f"{item['accepted']} generated schedules    ·    {item['count'] - item['accepted']} fallbacks",
        12,
        MUTED,
    )
    label(right, 88, "Relative to the development-selected evolutionary agent", 12, MUTED)
    families = ("gemm", "distance", "axpby", "transpose", "bias_relu", "silu_gate")
    names = (
        "Matrix product",
        "Squared distance",
        "Weighted sum",
        "Transpose",
        "Bias + ReLU",
        "SiLU gate",
    )
    for j, name in enumerate(("Small", "Regular", "Strided", "Large")):
        label(181 + 76 * j, 116, name, 11, MUTED, bold, "center")
    for i, (op, name) in enumerate(zip(families, names, strict=True)):
        y = 125 + 25 * i
        label(left, y + 15.4, name, 12.5, INK)
        rows = [r for r in data["primary_rows"] if r["op"] == op]
        if len(rows) != 4 or not rows[2]["task"].endswith("-s2"):
            raise ValueError("check workload labels")
        for j, row in enumerate(rows):
            x = 145 + 76 * j
            yes = row["accepted"]
            fill = TEAL if yes and row["speed"] >= 1.10 else PALE if yes else BACK
            rect(x, y, 72, 22, fill)
            label(
                x + 36,
                y + 15.2,
                f"{row['speed']:.3f}×" if yes else "–",
                11.5,
                WHITE if fill == TEAL else INK if yes else MUTED,
                bold if yes else "Vera",
                "center",
            )
    label(left, 297, "Dashes keep the incumbent. Dark cells gained at least 10%.", 11.5, MUTED)
    width = w - right - 20
    for i, (title, key, units) in enumerate(
        (("Modeled worker time", "gpu_seconds", " s"), ("Metered inference", "tokens", " tokens"))
    ):
        y = 120 + 66 * i
        ratio = item[key] / base[key]
        label(right, y, title, 13, INK, bold)
        label(right + width, y, f"{ratio * 100:.1f}%", 16, TEAL, bold, "right")
        rect(right, y + 9, width, 11, BACK)
        rect(right, y + 9, width * ratio, 11, TEAL)
        rect(right + width / 2 - 0.75, y + 6, 1.5, 17, INK)
        fmt = ",.0f" if key == "tokens" else ".1f"
        text = f"{item[key]:{fmt}} of {base[key]:{fmt}}{units}"
        label(right, y + 37, text, 11.5, MUTED)
        label(right + width, y + 37, "Half-budget mark", 11, MUTED, "Vera", "right")
    rect(right, 242, width, 1, RULE)
    label(right, 266, "Including source preparation", 12.5, INK, bold)
    label(right + width, 266, f"{data['criteria']['cold_gpu_ratio']:.2f}×", 16, RUST, bold, "right")
    label(
        right,
        288,
        f"The half-time threshold needs {data['criteria']['min_reuses_for_half_gpu']} uses of the archive.",
        11.5,
        MUTED,
    )
    pdf.showPage()
    pdf.save()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT / "docs/overview.png")
    p.add_argument("--work", type=Path, default=ROOT / "scratch/overview")
    a = p.parse_args()
    a.work.mkdir(exist_ok=True, parents=True)
    src = a.work / "chart.pdf"
    render(json.loads((ROOT / "results/test/scenario.json").read_text()), src)
    a.out.parent.mkdir(exist_ok=True, parents=True)
    fc = a.work / "fonts.conf"
    cache = a.work / "font-cache"
    cache.mkdir(exist_ok=True)
    fc.write_text(
        "<fontconfig><cachedir>" + escape(str(cache.resolve())) + "</cachedir></fontconfig>"
    )
    subprocess.run(
        [
            "pdftoppm",
            "-scale-to",
            "1800",
            "-singlefile",
            "-png",
            str(src),
            str(a.out.with_suffix("")),
        ],
        env=dict(os.environ, FONTCONFIG_FILE=str(fc.resolve())),
        check=True,
    )
