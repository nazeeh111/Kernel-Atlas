"""Run the simulation, caching complete families and model receipts."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from atlas.archive import PROFILES
from atlas.core import save
from atlas.experiment import install_run, operating_points, run_epoch, select_reference
from atlas.model import Model
from atlas.simulator import DESIGN


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--phase", choices=("development", "test"), default="development")
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--receipts", type=Path, required=True)
    p.add_argument("--llama")
    p.add_argument("--gguf")
    p.add_argument("--policies", nargs="+", choices=DESIGN["comparators"])
    args = p.parse_args()
    device = PROFILES["validation"]
    if args.phase == "test":
        from atlas.freeze import verify

        verify()
        device = PROFILES["target_scenario"]
    model = Model(args.receipts, args.llama, args.gguf)
    policies = args.policies or DESIGN["comparators"]
    runs = []
    for mode in policies:
        print(device, mode, flush=True)
        run = run_epoch(device, mode, model, args.work)
        install_run(run, args.out, model)
        runs.append(run)
        print(
            [
                (
                    p["checkpoint"],
                    round(p["speed"], 4),
                    p["accepted"],
                    round(p["gpu_seconds"], 1),
                    p["tokens"],
                )
                for p in operating_points([run])
            ],
            flush=True,
        )
    if set(policies) == set(DESIGN["comparators"]):
        # Canonicalize the report even when workers were requested in a different order.
        runs.sort(key=lambda run: DESIGN["comparators"].index(run["policy"]))
        pts = operating_points(runs)
        save(args.out / "points.json", pts)
        if args.phase == "development":
            winner = select_reference(pts)
            save(
                args.out / "reference.json",
                dict(policy=winner, checkpoint=max(DESIGN["checkpoints"])),
            )
            print("reference", winner, flush=True)


if __name__ == "__main__":
    main()
