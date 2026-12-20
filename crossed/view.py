"""Compile a single self-contained view of the final cap-16 comparison."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from atlas.core import ROOT, atomic, emit, file_hash, read
from atlas.metrics import dominates
from stability.inputs import unpack

from . import frame as f
from .comparison import minimum, winner
from .criteria import HORIZONS, average, compare
from .specialize import ARCHES, RELEASE

WEB = ROOT / "explorer"
DEST = ROOT / "docs/fixed.html"


def rows(name):
    with name.open(newline="") as src:
        return list(csv.DictReader(src))


def serialize(points, choices, app, files, champion, draws):
    bundles = []
    occurrences = {}
    archive = set()
    for p, s in draws:
        group = {m: points[p, s, m] for m in (f.CANDIDATE, *f.AGENTS)}
        a = group[f.CANDIDATE]
        archive.add(a["source_seconds"])
        if a["tokens"] != 0 or any(
            group[m]["source_seconds"] or not group[m]["tokens"] for m in f.AGENTS
        ):
            raise ValueError("changed cost semantics")
        tasks = choices[p, s]
        if (
            len(tasks) != 24
            or len({t["task"] for t in tasks}) != 24
            or sum(bool(t["source"]) for t in tasks) != a["accepted"]
        ):
            raise ValueError("unexpected task set")
        for t in tasks:
            if t["source"]:
                if files[t["source"]] != emit(t["op"], t["winner"]):
                    raise ValueError("source identity drift")
                occurrences[t["source"]] = True
            elif t["speed"] != 1.0 or t["winner"] != "incumbent":
                raise ValueError("invalid fallback")
        bundles.append(
            dict(
                profile=p,
                seed=s,
                target=ARCHES[p],
                tasks=tasks,
                fastest=winner(group),
                minimum={m: minimum(a, group[m]) for m in f.AGENTS},
                points={
                    m: dict(
                        speed=v["speed"],
                        admitted=v["accepted"],
                        worker=v["gpu_seconds"],
                        first=v["marginal_first_seconds"],
                        tokens=v["tokens"],
                        attempts=v["attempts"],
                        failed=v["failed"],
                    )
                    for m, v in group.items()
                },
                payback=app[p, s],
            )
        )
    means = {m: average([points[p, s, m] for p, s in draws]) for m in f.AGENTS}
    if set(occurrences) != set(files) or len(archive) != 1 or winner(means) != champion:
        raise ValueError("wrong source bundle or reference")
    return dict(
        draws=bundles,
        agents=list(f.AGENTS),
        champion=champion,
        kernels=files,
        archive=archive.pop(),
    )


def frontier_grid(payload, priced):
    """Keep the same checkpoint on every axis and check the published memberships."""
    coordinates = {}
    for row in priced:
        draw = row["profile"], int(row["seed"])
        key = row["policy"], int(row["checkpoint"])
        point = coordinates.setdefault(draw, {}).setdefault(
            key, dict(policy=key[0], cap=key[1], fees={}, front=[])
        )
        if row["archive"] in point["fees"]:
            raise ValueError("duplicated front")
        if row["frontier"] not in ("True", "False"):
            raise ValueError("invalid membership")
        point["fees"][row["archive"]] = float(row["worker_s"])
        if row["frontier"] == "True":
            point["front"].append(row["archive"])
        for k, v in (
            ("speed", float(row["speed"])),
            ("tokens", int(row["tokens"])),
            ("admitted", int(row["accepted"])),
        ):
            if point.setdefault(k, v) != v:
                raise ValueError("archive prices changed a decision")
    keys = {str(n or "available") for n in HORIZONS}
    for draw in payload["draws"]:
        panel = coordinates.pop((draw["profile"], draw["seed"]))
        if set(panel) != {(m, c) for m in f.MODES for c in f.CAPS}:
            raise ValueError("incomplete checkpoint panel")
        for m, v in draw["points"].items():
            p = panel[m, 16]
            if v["worker"] != p["fees"]["available"] or any(
                p[k] != v[k] for k in ("admitted", "speed", "tokens")
            ):
                raise ValueError("frontier disagrees with the paired report")
        grid = list(panel.values())
        for h in keys:
            prices = [
                dict(
                    speed=p["speed"],
                    coverage=p["admitted"] / 24,
                    gpu_seconds=p["fees"][h],
                    tokens=p["tokens"],
                )
                for p in grid
            ]
            for p, row in zip(grid, prices, strict=True):
                expected = not any(dominates(other, row) for other in prices)
                if set(p["fees"]) != keys or expected != (h in p["front"]):
                    raise ValueError("invalid joint frontier")
        draw["grid"] = grid
    if coordinates:
        raise ValueError("unexpected draw in frontier")
    return payload


def data():
    summary = read(f.OUT / "summary.json")
    manifest = read(RELEASE / "manifest.json")
    if not (
        summary["lock"] == manifest["lock"] == read(f.LOCK)["root"]
        and summary["gpu_action"] == manifest["gpu_action"] == "keep"
    ):
        raise ValueError("different study identity")
    for name, expected in manifest["files"].items():
        if Path(name).name != name or file_hash(RELEASE / name) != expected:
            raise ValueError("changed export")
    files = {k: (RELEASE / k).read_text() for k in manifest["files"] if k.endswith(".cu")}
    champion = summary["uncertainty"]["draw"]["winner"]
    points = {}
    for r in rows(f.OUT / "points.csv"):
        if (
            r["archive"] != "available"
            or int(r["checkpoint"]) != 16
            or r["policy"] not in (f.CANDIDATE, *f.AGENTS)
        ):
            continue
        key = r["profile"], int(r["seed"]), r["policy"]
        if key in points:
            raise ValueError("repeated operating point")
        points[key] = {
            k: float(r[k])
            for k in ("speed", "gpu_seconds", "marginal_first_seconds", "source_seconds")
        }
        points[key].update({k: int(r[k]) for k in ("attempts", "failed", "accepted", "tokens")})
    if len(points) != 115:
        raise ValueError("partial comparison")
    cases = unpack(f.OUT / "decisions.json.gz")
    index = {(r["profile"], r["seed"], r["task"]): r for r in cases if r["policy"] == f.CANDIDATE}
    if len(index) != 552:
        raise ValueError("partial transfer decisions")
    choices = {d: [] for d in f.DRAWS}
    for entry in rows(RELEASE / "selections.csv"):
        p, s = entry["profile"], int(entry["seed"])
        t = index.pop((p, s, entry["task"]))
        if (
            entry["gpu_action"] != "keep"
            or entry["target"] != ARCHES[p]
            or t["winner"] != entry["simulated_selection"]
            or t["speed"] != float(entry["simulated_speed"])
            or bool(entry["source"]) != t["accepted"]
        ):
            raise ValueError("decision mismatch")
        row = {k: t[k] for k in ("task", "op", "split", "category", "winner", "offered", "speed")}
        row["source"] = entry["source"] or None
        if row["source"]:
            if entry["sha256"] != manifest["files"][row["source"]]:
                raise ValueError("inconsistent selection digest")
            row.update(
                block=int(entry["block_x"]), grid=int(entry["grid_x"]), sha256=entry["sha256"]
            )
        choices[p, s].append(row)
    app = {}
    for row in rows(f.OUT / "application.csv"):
        if row["policy"] == f.CANDIDATE:
            app[row["profile"], int(row["seed"])] = {
                str(n or "available"): int(row["calls_" + str(n or "available")])
                if row["calls_" + str(n or "available")]
                else None
                for n in HORIZONS
            }
    for n in HORIZONS:
        matched = sum(
            compare(points[p, s, f.CANDIDATE], points[p, s, champion], n)["joint"]
            for p, s in f.DRAWS
        )
        if matched != summary["goals"][str(n or "available")]["by_agent"][champion]["joint"]:
            raise ValueError("report does not balance")
    payload = serialize(points, choices, app, files, champion, f.DRAWS)
    return frontier_grid(payload, rows(f.OUT / "points.csv"))


def markup(payload):
    encoded = json.dumps(payload, allow_nan=False, separators=(",", ":"), sort_keys=True).replace(
        "<", r"\u003c"
    )
    content = (WEB / "fixed.html").read_text()
    for name, body in (
        ("css", (WEB / "fixed.css").read_text()),
        ("js", (WEB / "fixed.js").read_text()),
        ("data", encoded),
    ):
        slot = "<!--" + name + "-->"
        if content.count(slot) != 1:
            raise ValueError("invalid template")
        content = content.replace(slot, body)
    return content


def check():
    payload = data()
    if markup(payload).encode() != DEST.read_bytes():
        raise ValueError("rebuild the fixed comparison view")
    return dict(
        draws=len(payload["draws"]),
        kernels=len(payload["kernels"]),
        frontier_points=sum(len(d["grid"]) for d in payload["draws"]),
        sha256=file_hash(DEST),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.out:
        atomic(args.out, markup(data()))
    else:
        print(check())
