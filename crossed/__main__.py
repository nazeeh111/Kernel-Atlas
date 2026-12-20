"""Simulate the fixed optimizer on a device descriptor or verify an existing run."""

import argparse
from pathlib import Path

from scripts.recount import CONFIG

from . import optimizer as runner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path, help="generate a new campaign in this directory")
    mode.add_argument(
        "--verify", type=Path, help="regenerate the supplied campaign and compare every decision"
    )
    parser.add_argument(
        "--device",
        type=Path,
        help="JSON object with name, vendor, bandwidth in GB/s, fp32 in TFLOP/s and wave",
    )
    parser.add_argument("--seed", type=int, help="nonnegative simulation seed")
    parser.add_argument("--task", help="task ID for a separate host proof at 16 trials")
    parser.add_argument("--proof", type=Path, help="new proof directory outside the campaign")
    parser.add_argument("--llc", type=Path, help="path to LLVM llc with NVPTX support")
    args = parser.parse_args()
    if args.verify and (args.device or args.seed is not None):
        parser.error("replay reads the original device and seed")
    if bool(args.proof) != bool(args.task) or (args.llc and not args.task):
        parser.error("give both --proof and --task for a functional check")
    if args.proof and args.proof.resolve().is_relative_to((args.verify or args.out).resolve()):
        parser.error("the proof must live outside the campaign")
    if args.verify:
        summary, choices = runner.replay(args.verify)
    else:
        spec = runner.parse(args.device) if args.device else runner.STANDARD
        seed = args.seed if args.seed is not None else CONFIG["target_seed"]
        summary, choices = runner.generate(spec, seed, args.out)
    print("Simulation", summary["descriptor"]["name"], "seed", summary["seed"], flush=True)
    for cap, d in summary["checkpoints"].items():
        print(
            f"Cap {cap:>2}   {d['speed']:.5f}x   {d['accepted']}/24 admitted   {d['gpu_seconds']:.2f} modeled worker-seconds   {d['tokens']} tokens"
        )
    print(
        "Physical action is keep. The search produces candidate files for evaluation.", flush=True
    )
    if args.proof:
        tests = runner.check_choice(summary, choices, args.task, args.proof, args.llc)
        print(tests.get("scope", tests.get("reason")), args.proof / "checks.json")


if __name__ == "__main__":
    main()
