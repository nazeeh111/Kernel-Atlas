"""Price incomplete diagnostic runs without adding them to any optimizer's primary bill."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from atlas.core import ROOT, digest, read, save

from . import cutoffs

RESULT = ROOT / "results/deadline-reserve.json"


def totals(journal, summary):
    events = journal["events"]
    states = Counter(row["state"] for row in events)
    if (
        set(states) - {"complete", "recovered", "interrupted", "failed"}
        or dict(states) != summary["attempts"]
    ):
        raise ValueError("unresolved diagnostic event")
    extra = []
    done = 0
    for row in events:
        job = row["job"]
        ceiling = job["worker_ns"]
        if job["index"] != done or type(ceiling) is not int or ceiling < 0:
            raise ValueError("unordered or unpriced diagnostic")
        if row["state"] in ("complete", "recovered"):
            done += 1
        else:
            extra.append(dict(job=job, state=row["state"], reserved_ns=ceiling))
    if done != summary["runs"] or (events and events[-1]["state"] in ("failed", "interrupted")):
        raise ValueError("incomplete diagnostic campaign")
    reserve = sum(row["reserved_ns"] for row in extra)
    paid = summary["modeled_worker_ns"]
    return dict(
        scope="additional serial simulation, including the full ceiling for each unfinished attempt",
        journal=digest(journal),
        completed=done,
        completed_worker_ns=paid,
        partial_attempts=extra,
        reserved_worker_ns=reserve,
        upper_worker_ns=paid + reserve,
        known_host_wall_s=summary["known_cpu_wall_s"],
        missing_host_remainders=summary["unknown_remainders"],
        tokens=0,
        physical_gpu_hours=None,
    )


def calculate(summary):
    log = read(cutoffs.TRACES / "starts.json")
    sealed = read(cutoffs.TRACES / "complete.json")
    if sealed != {"lock": summary["lock"], "journal": digest(log)}:
        raise ValueError("incorrect diagnostic journal")
    return totals(log, summary)


def verify(summary):
    out = calculate(summary)
    if digest(read(RESULT)) != digest(out):
        raise ValueError("wrong diagnostic reserve")
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, help="fresh JSON destination")
    args = p.parse_args()
    data = cutoffs.verify()
    if args.out:
        if args.out.exists():
            p.error("supply a new output path")
        save(args.out, calculate(data))
    else:
        print(verify(data))
