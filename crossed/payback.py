"""Reprice the same application under both transfer policies, with clean host evidence."""

from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path

from atlas.analysis import application
from atlas.checks import equivalent
from atlas.core import ROOT, emit, file_hash, read, save
from atlas.metrics import payback
from challenge.runs import stats
from scripts import host_intervals, verify
from tiles import digits

from . import evidence
from . import frame as f
from .collect import scenario

SOURCE = ROOT / "traces/host-replication"
DEST = ROOT / "results/host-replication.json"


def clean(transfer, graph, classification, ptx, revision=None):
    if (
        any(row["clean_checkout"] is not True for row in (transfer, graph))
        or classification["clean"] is not True
    ):
        raise ValueError("a clean checkout is required")
    versions = {transfer["git_head"], graph["git_head"], classification["revision"]}
    if None in versions or len(versions) != 1 or (revision and revision not in versions):
        raise ValueError("different checkout")
    bias, pipeline = verify.paybacks(transfer, graph, ptx)
    nearest = digits.report(classification)
    ci = host_intervals.summarize_rounds(graph)
    if any(row["gpu_action"] != "keep" for row in (bias, pipeline, nearest, ci)):
        raise ValueError("unqualified hardware decision")
    return dict(
        revision=versions.pop(),
        transfer=bias,
        graph=pipeline,
        uncertainty=ci,
        digits=nearest,
        ptx=file_hash(ptx),
        sources=graph["identity"]["sources"],
    )


def reprice(root, host):
    p, s = f.DRAWS[0]
    cell = p, s, f.CANDIDATE
    run = evidence.episode(cell, root)
    before = host["transfer"]["modeled_application"]
    after = application(run, scenario(*cell), 16)
    # The earlier and later policies happen to select exactly the same graph.
    # A new graph would need a new host execution.
    equivalent(before["steps"], after["steps"])
    for stage in after["steps"]:
        if stage["selected"] == "incumbent":
            continue
        name = stage["task"].split("-")[0]
        checksum = sha256(emit(name, stage["selected"]).encode()).hexdigest()
        if checksum != host["sources"][name + ".cu"]:
            raise ValueError("the graph kernel has changed")
    price = stats(run, 16)
    for n, k in ((None, "target"), (1, "cold")):
        end = price["gpu_seconds"] + (price["source_seconds"] if n else 0)
        equivalent(after[k], payback(end, after["before_us"], after["after_us"]))
    return dict(
        gpu_action="keep",
        profile=p,
        seed=s,
        host=host,
        simulation=dict(
            original=before, budgeted=after, policy=f.CANDIDATE, cap=16, identical_stages=True
        ),
    )


def archived(root):
    return reprice(
        root,
        clean(
            read(SOURCE / "transfer.json"),
            read(SOURCE / "graph.json"),
            read(SOURCE / "digits.json"),
            SOURCE / "transfer.ptx",
            f.PARENT,
        ),
    )


def check():
    result = archived(read(f.LOCK)["root"])
    equivalent(read(DEST), result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, help="new payback record")
    p.add_argument("--host", type=Path, help="output of scripts/verify.py --fresh --llc")
    p.add_argument(
        "--digits", type=Path, help="output of python -m tiles.digits on the same checkout"
    )
    a = p.parse_args()
    root = f.check()
    if a.host or a.digits:
        if not (a.host and a.digits and a.out):
            p.error("provide both input directories and a new --out")
        host = clean(
            read(a.host / "transfer/raw.json"),
            read(a.host / "graph/raw.json"),
            read(a.digits / "raw.json"),
            a.host / "transfer/ir/kernels.ptx",
        )
        result = reprice(root, host)
        equivalent(result["simulation"], check()["simulation"])
    else:
        result = archived(root) if a.out else check()
    if a.out:
        if a.out.exists():
            raise FileExistsError("choose a new report path")
        save(a.out, result)
    for name in ("original", "budgeted"):
        print(name, "simulated", result["simulation"][name]["target"])
    print("Host graph", result["host"]["graph"]["cpu_payback"])
    print("Digits", result["host"]["digits"]["host_payback"])
    print("GPU action", result["gpu_action"])
