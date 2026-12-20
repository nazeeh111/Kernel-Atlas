"""One offline readback of the release. No CUDA execution or model generation.

Use --full to replay the prompted trajectories and PTX. Add --regenerate
for independent replay of all the conditional timing streams. The
optional raw archives and PDF inspection are reported separately
from this release's original experiments. Each stage leaves a checkpoint.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from atlas.checks import equivalent
from atlas.core import ROOT, file_hash, read, save
from scripts import (
    audit_cost,
    clean_check,
    duration_cost,
    duration_readback,
    explorer,
    forecast_audit,
    host_series,
    matched,
    measurements,
    paper,
    portable_audit,
    recount,
    reinfer,
    robustness,
    unseen_audit,
    worker_bounds,
)

PUBLIC = ROOT / "output"
RESULTS = ROOT / "results"


def archive_checks(database=None, turing=None, bootstrap=False):
    first = forecast_audit.audit(turing)
    second = portable_audit.audit(database)
    third = unseen_audit.audit(database, bootstrap)
    for relative, got, unused in (
        ("replication", first, {"target_objects_checked": 0} if not turing else {}),
        ("portability", second, {"checked_upstream": None} if not database else {}),
        (
            "unseen",
            third,
            ({} if database else {"upstream": None})
            | ({} if bootstrap else {"bootstrap_endpoints": None}),
        ),
    ):
        expected = read(RESULTS / relative / "readback.json")
        equivalent(got, expected | unused)
    cost = None
    if database:
        cost = duration_readback.audit(database, RESULTS / "diagnostics/duration.csv")
        equivalent(cost, read(RESULTS / "diagnostics/duration-readback.json"))
    return {
        "turing": first,
        "cross_vendor": second,
        "additional_operators": third,
        "raw_duration_prices": cost,
    }


def transfer(full):
    bill = clean_check.check(full)
    equivalent(bill, read(RESULTS / "diagnostics/clean.json"))
    if bill["verified_gpu_savings"] is not None or bill["gpu_action"] != "keep":
        raise ValueError("ineligible claim")
    history = host_series.summarize()
    equivalent(history, read(RESULTS / "diagnostics/host-series.json"))
    return bill | {"host_series": history}


def policies():
    result = recount.recount(RESULTS / "frontiers")
    equivalent(result, read(RESULTS / "frontiers/readback.json"))
    sensitivity = robustness.run()
    equivalent(sensitivity, read(RESULTS / "diagnostics/robustness.json"))
    totals, pairs, same = matched.analyze(
        RESULTS / "frontiers/points.csv", RESULTS / "diagnostics/checkpoints.csv"
    )
    equivalent(totals, read(RESULTS / "diagnostics/matched.json"))
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as work:
        for name, rows in (("matched-all.csv", pairs), ("matched-agents.csv", same)):
            path = Path(work) / name
            matched.write(path, rows)
            if path.read_bytes() != (RESULTS / "diagnostics" / name).read_bytes():
                raise ValueError("different paired controls in " + name)
    return {"full": result, "matched": totals["pools"]["agents_matched"]}


def purchases():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as work:
        tmp = Path(work)
        target = tmp / "measurements.html"
        duration_cost.write(tmp)
        measurements.generate(target, tmp)
        if target.read_bytes() != (ROOT / "docs/measurements.html").read_bytes():
            raise ValueError("different interactive report")
        for name in (
            "discordance.csv",
            "profile-outcomes.csv",
            "trial-overlap.csv",
            "duration.csv",
            "duration.json",
        ):
            if (tmp / name).read_bytes() != (
                RESULTS / "diagnostics" / name
            ).read_bytes():
                raise ValueError("different diagnostic results")
        return {"standalone_html": file_hash(target)}


def model(full):
    if full:
        equivalent(
            reinfer.check(reinfer.DEFAULT), read(reinfer.DEFAULT / "completed.json")
        )
    bill = audit_cost.rollup(reinfer.DEFAULT)
    equivalent(bill, read(RESULTS / "replication-costs.json"))
    return {"paths_replayed": full, "costs": bill}


def confirmation(full, regenerate):
    """Verify the frozen cohort and rebuild the repeatability estimates."""
    from stability import summary, validate

    directory = RESULTS / "stability"
    traces = ROOT / "traces/stability"
    check = validate.reader(traces, directory, regenerate=regenerate, assembly=full)
    expected = read(directory / "readback.json")
    if not regenerate:
        expected["regenerated_triplets"] = None
    if not full:
        expected["ptx_cases_reexecuted"] = None
    equivalent(check, expected)
    report, rows, offers = summary.analyze(
        traces / "panels", traces / "builds", check["lock"]
    )
    equivalent(report, read(directory / "summary.json"))
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        out = Path(tmp)
        summary.write(out, report, rows, offers)
        for name in ("comparisons.csv", "offers.csv"):
            if (directory / name).read_bytes() != (out / name).read_bytes():
                raise ValueError("changed repeat table " + name)
        bounds = worker_bounds.write(out, lock=check["lock"])
        equivalent(bounds, read(RESULTS / "diagnostics/worker-bounds.json"))
        if (out / "worker-bounds.csv").read_bytes() != (
            RESULTS / "diagnostics/worker-bounds.csv"
        ).read_bytes():
            raise ValueError("different worker margins")
        explorer.build(out / "explorer.html")
        if (out / "explorer.html").read_bytes() != (
            ROOT / "docs/explorer.html"
        ).read_bytes():
            raise ValueError("different frontier explorer")
        return {
            "independent": check,
            "repeatable": report["repeatable_original_passes"],
            "meter": report["cost"],
            "worker_bounds": bounds["scenarios"],
            "html_sha256": file_hash(out / "explorer.html"),
        }


def document(pdf):
    archive = PUBLIC / "Kernel-Atlas-arXiv.tar.gz"
    compiled = PUBLIC / "pdf/Kernel-Atlas.pdf"
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        paper.unpack(archive, Path(tmp), paper.source_files())
    result = {"bundle_sha256": file_hash(archive), "pdf_sha256": file_hash(compiled)}
    expected = read(PUBLIC / "paper.json")
    equivalent(result["bundle_sha256"], expected["archive_sha256"])
    equivalent(result["pdf_sha256"], expected["sha256"])
    if pdf:
        checked = paper.inspect(compiled)
        for field in ("title", "references", "distinct_external_links", "fonts"):
            equivalent(checked[field], expected[field])
        equivalent(len(checked["pages"]), expected["pages"])
    return dict(result, inspected_fonts_and_links=pdf)


def run(args):
    args.out.parent.mkdir(exist_ok=True, parents=True)
    # A recheck never purchases anything. Use a separate report each time.
    args.out.touch(exist_ok=False)
    record = {
        "scope": "offline consistency, no release authority",
        "complete": False,
        "hardware": "keep",
        "stages": {},
    }
    stages = {
        "transfer": lambda: transfer(args.full),
        "archives": lambda: archive_checks(args.clblast, args.turing, args.bootstrap),
        "measurements": purchases,
        "frontier": policies,
        "inference": lambda: model(args.full),
        "confirmation": lambda: confirmation(args.full, args.regenerate),
        "paper": lambda: document(args.pdf),
    }
    for label, action in stages.items():
        print("Checking", label, flush=True)
        row = {"state": "checking"}
        record["stages"][label] = row
        save(args.out, record)
        start = time.monotonic()
        try:
            row["data"] = action()
            row["state"] = "checked"
        except BaseException as exc:
            row.update(state="failed or interrupted", error=type(exc).__name__)
            raise
        finally:
            row["wall_s"] = time.monotonic() - start
            save(args.out, record)
    record["complete"] = True
    save(args.out, record)
    print("Verified all seven stages. GPU action keep. Allocation savings unverified.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True, help="new JSON report file")
    p.add_argument("--clblast", type=Path, help="original pinned database.json.gz")
    p.add_argument("--turing", type=Path, help="directory of nine original objects")
    p.add_argument(
        "--bootstrap",
        action="store_true",
        help="also rederive operator intervals with NumPy",
    )
    p.add_argument("--pdf", action="store_true", help="check fonts and URLs with pypdf")
    p.add_argument(
        "--full", action="store_true", help="also replay PTX and model paths"
    )
    p.add_argument(
        "--regenerate",
        action="store_true",
        help="regenerate every conditional confirmation triplet using NumPy 2.3.5",
    )
    run(p.parse_args())
