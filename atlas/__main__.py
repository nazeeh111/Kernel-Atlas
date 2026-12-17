"""Small offline interface. No network or provider credentials needed."""

import argparse
import json
from pathlib import Path

from .core import OPS, SCHEDULES, Task, emit, read, save


def main():
    parser = argparse.ArgumentParser(prog="python3 -m atlas")
    commands = parser.add_subparsers(dest="cmd", required=True)
    generate = commands.add_parser("emit", help="write a CUDA translation unit to stdout")
    generate.add_argument("op", choices=OPS)
    generate.add_argument("code", choices=SCHEDULES)
    check = commands.add_parser("smoke", help="transfer a schedule and time a host pipeline")
    check.add_argument("--out", type=Path, default=Path("scratch/smoke.json"))
    check.add_argument("--pairs", type=int, default=41)
    cost = commands.add_parser("payback", help="recompute pipeline payback from raw host timings")
    cost.add_argument("path", type=Path)
    for cmd in ("plan", "simulate"):
        one = commands.add_parser(
            cmd,
            help="propose the next schedule"
            if cmd == "plan"
            else "simulate a one-task search without making a deployment decision",
        )
        one.add_argument("op", choices=OPS)
        one.add_argument("rows", type=int)
        one.add_argument("cols", type=int)
        one.add_argument("--inner", type=int, default=1)
        one.add_argument("--stride", type=int, default=1)
        one.add_argument("--attempts", type=int, default=8)
        one.add_argument("--out", type=Path)
        if cmd == "plan":
            one.add_argument("--bandwidth", type=float, required=True, help="GB/s")
            one.add_argument(
                "--fp32-tflops", dest="fp32", type=float, required=True, help="FP32 TFLOP/s"
            )
            one.add_argument("--vendor", default="NVIDIA")
            one.add_argument("--wave", type=int, choices=[32, 64], default=32)
            one.add_argument("--measurements", type=Path)
        else:
            one.add_argument("--device", choices=["W6600", "H100"], default="W6600")
    args = parser.parse_args()
    if args.cmd == "emit":
        print(emit(args.op, args.code), end="")
        return
    if args.cmd in ("plan", "simulate"):
        from .archive import DEVICES
        from .cli_plan import plan
        from .policy import Device

        t = Task(args.op, args.rows, args.cols, args.inner, args.stride)
        if args.cmd == "simulate":
            result = plan(t, DEVICES[args.device], args.attempts, simulate=True)
        else:
            device = Device("new", args.vendor, args.bandwidth, args.fp32, args.wave)
            result = plan(
                t,
                device,
                args.attempts,
                measurements=read(args.measurements) if args.measurements else None,
            )
        if args.out:
            save(args.out, result)
        report = {k: v for k, v in result.items() if k not in ("confirmation", "attempts")}
        report["trials"] = [
            {k: r[k] for k in ("code", "action", "gain", "failed") if k in r}
            for r in result["attempts"]
        ]
    else:
        from .host import smoke, summarize

        if args.cmd == "smoke":
            trace = smoke(args.out.parent, args.pairs)
            save(args.out, trace)
            report = summarize(read(args.out))
        else:
            report = summarize(read(args.path))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
