"""Sanitized validation of each template instantiation, without a GPU."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from atlas.core import OPS, SCHEDULES, save
from atlas.host import rebuild

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("scratch/grid"))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    for index, op in enumerate(OPS):
        target = args.out / (op + ".json")
        record = rebuild([(op, code) for code in SCHEDULES], 2491 + index, args.out)
        save(target, record)
        print(
            op,
            len(record["cases"]),
            max(r["error_over_bound"] for r in record["cases"]),
            flush=True,
        )
