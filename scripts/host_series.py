"""Reprice all previously recorded clean graph executions, one checkout at a time.

The same program and input generator face the same three competing CPU paths.
Pool rounds only within a run. All builds, including the noisy ones, stay in.
"""

from __future__ import annotations

import argparse
import math
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from atlas.checks import equivalent
from atlas.core import ROOT, file_hash, read, save
from scripts import host_intervals, verify

T = ROOT / "traces"
RUNS = (
    (
        "clean",
        "application",
        "2dc60f67261f5bc381741190406a1c587cccb5b7",
        "f16f913e4f87931b1b6c644bb82e7e667130b440",
    ),
    (
        "clean-rebuild/transfer",
        "clean-rebuild/graph",
        "6536ce7b0776290bdc792dcebeda3c6d76a6b367",
        "6536ce7b0776290bdc792dcebeda3c6d76a6b367",
    ),
    (
        "release-host/transfer",
        "release-host/graph",
        "35d0fee7ab8accfa19bf163fdeec8b7fd45fac63",
        "35d0fee7ab8accfa19bf163fdeec8b7fd45fac63",
    ),
)


def identity(data, sha):
    if data["git_head"] != sha or data["clean_checkout"] is not True:
        raise ValueError("expected the registered clean checkout")


def summarize():
    rows = []
    sources = []
    for i, (td, gd, a, b) in enumerate(RUNS):
        transfer = T / td
        graph = T / gd
        x = read(transfer / "raw.json")
        y = read(graph / "raw.json")
        identity(x, a)
        identity(y, b)
        ptx = (transfer if i != 2 else T / "clean-rebuild/transfer") / "transfer.ptx"
        t, g = verify.paybacks(x, y, ptx)
        equivalent(t, read(transfer / "payback.json"))
        equivalent(g, read(graph / "payback.json"))
        ci = host_intervals.summarize_rounds(y)
        intervals = (
            ROOT / "results/diagnostics/graph-intervals.json"
            if i == 0
            else graph / "intervals.json"
        )
        equivalent(ci, read(intervals))
        sources.append(
            {
                "files": y["identity"]["sources"],
                "transfer": x["selection"]["file_sha256"],
                "ptx": file_hash(ptx),
                "task": t["task"],
                "schedule": t["code"],
                "projection": g["simulated_target_payback"],
            }
        )
        baseline = g["pooled"]["incumbent"]
        if ci["replicate_sizes"] != [41, 41] or any(
            v["gpu_action"] != "keep" for v in (t, g, ci)
        ):
            raise ValueError("incorrect comparison scope")
        wave = ci["sensitivity"][1]
        reps = g["replicates"]
        if (
            wave["block"] != 5
            or len(reps) != 2
            or len({q["binary"] for q in y["builds"]}) < 2
        ):
            raise ValueError("missing build or block analysis")
        series = [r for build in y["builds"][1:] for r in build["data"]["rounds"]]
        direct_win = sum(x["generated"] < x[baseline] for x in map(dict, series))
        rows.append(
            {
                "transfer_revision": a,
                "graph_revision": b,
                "graph_reference": baseline,
                "incumbent_us": ci["observed"]["before_us"],
                "generated_us": ci["observed"]["after_us"],
                "ratio": ci["observed"]["ratio"],
                "block5_interval": wave["intervals"]["ratio"],
                "positive_resamples": wave["positive_draws"],
                "resamples": ci["draws"],
                "positive_paired_rounds": direct_win,
                "rounds": len(series),
                "builds": [
                    {
                        k: v[k]
                        for k in ("incumbent", "incumbent_us", "generated_us", "passes")
                    }
                    for v in reps
                ],
                "graph_payback": g["cpu_payback"],
                "graph_qualified": g["both_builds_and_pool"],
                "transfer_payback": t["host_payback"],
                "transfer_kernel": t["host_timing"]["kernel"]["passes"],
                "transfer_pipeline": t["host_timing"]["pipeline"]["passes"],
            }
        )
    for source in sources[1:]:
        equivalent(source, sources[0])
    return {
        "scope": "three time series on a shared CPU host, no across-run pooling",
        "verified_program": sources[0],
        "series": rows,
        "total_graph_rounds": sum(r["rounds"] for r in rows),
        "optimized_builds": sum(len(r["builds"]) for r in rows),
        "reference_by_build": dict(
            Counter(t["incumbent"] for r in rows for t in r["builds"])
        ),
        "passing_builds": sum(t["passes"] for r in rows for t in r["builds"]),
        "metered_host_compilation_and_checks_s": math.fsum(
            r[k]["upfront_s"]
            for r in rows
            for k in ("graph_payback", "transfer_payback")
        ),
        "gpu_action": "keep",
        "allocation_gpu_hours": None,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path)
    result = summarize()
    out = p.parse_args().out
    if out:
        save(out, result)
    for r in result["series"]:
        print(
            r["graph_revision"][:7],
            r["ratio"],
            r["block5_interval"],
            r["positive_paired_rounds"],
        )
