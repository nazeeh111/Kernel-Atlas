"""Run the frozen final study or audit it with the supplied inference receipts."""

from __future__ import annotations

import argparse
from pathlib import Path

from atlas.core import ROOT

from .report import report
from .runs import BASE, register, search
from .seal import check, create


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="step", required=True)
    for item in ("freeze", "check"):
        sub.add_parser(item)
    for step in ("search", "report"):
        q = sub.add_parser(step)
        q.add_argument("--traces", type=Path, default=BASE)
        q.add_argument("--work", type=Path, default=ROOT / "scratch/challenge")
        q.add_argument("--modules", type=Path, required=True)
        if step == "search":
            q.add_argument("--meter", type=Path, required=True)
            q.add_argument("--llama", type=Path)
            q.add_argument("--gguf", type=Path)
        else:
            q.add_argument("--out", type=Path, required=True)
            q.add_argument("--llc", type=Path)
    args = p.parse_args()
    if args.step in ("freeze", "check"):
        print((create if args.step == "freeze" else check)()["root"])
    else:
        with register():
            (search if args.step == "search" else report)(args)


if __name__ == "__main__":
    main()
