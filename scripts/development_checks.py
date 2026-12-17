"""Reconstruct two extra preflight continuations on W6600 and their separate bill.

These diagnostics checked the continuation verifier with earlier, already chosen
discovery paths. The 18-run design selection does not use these results.
"""

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from atlas.archive import load_panel, store_panel
from atlas.checks import equivalent
from atlas.core import save
from atlas.experiment import SOURCE
from atlas.simulator import Scenario
from challenge.continuation import evaluate
from challenge.development import FOLDER
from challenge.evaluate import verify


def diagnostics(out):
    calibration = load_panel(SOURCE)["calibration"]
    rows = []
    for name in ("46117-255-0", "46117-283-35"):
        trace = load_panel(FOLDER / (name + ".json.gz"))["run"]
        if trace["seed"] != 46117 or trace["device"] != "W6600":
            raise ValueError("incorrect feasibility check")
        verify(trace)
        diagnostic = evaluate(trace, Scenario("W6600", 46117, calibration))
        dest = out / (name + ".json.gz")
        if dest.exists():
            equivalent(load_panel(dest), diagnostic)
        else:
            store_panel(dest, diagnostic)
        rows.append(dict(start=name, **diagnostic["summary"]))
    result = dict(
        scope="two W6600 preflight continuations",
        rows=rows,
        independent_selection=False,
        extra_worker_s=math.fsum(r["audit_worker_s"] for r in rows),
        tokens=0,
    )
    save(out / "summary.json", result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    print(diagnostics(p.parse_args().out)["extra_worker_s"])
