"""Small offline interface. No network or provider credentials needed."""
import argparse
import json
from pathlib import Path
from .core import OPS, SCHEDULES, emit, read, save


def main():
    parser = argparse.ArgumentParser(prog="python3 -m atlas")
    commands = parser.add_subparsers(dest="cmd", required=True)
    generate = commands.add_parser("emit", help="write a CUDA translation unit to stdout")
    generate.add_argument("op", choices=OPS)
    generate.add_argument("code", choices=SCHEDULES)
    check = commands.add_parser("smoke", help="perform an independent host transfer and payback check")
    check.add_argument("--out", type=Path, default=Path("scratch/smoke.json"))
    check.add_argument("--pairs", type=int, default=41)
    cost = commands.add_parser("payback", help="recompute pipeline payback from raw host timings")
    cost.add_argument("path", type=Path)
    args = parser.parse_args()
    if args.cmd == "emit":
        print(emit(args.op,args.code), end="")
        return
    from .host import smoke, summarize
    if args.cmd == "smoke":
        trace = smoke(args.out.parent,args.pairs)
        save(args.out,trace)
        report=summarize(read(args.out))
    else:
        report=summarize(read(args.path))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
