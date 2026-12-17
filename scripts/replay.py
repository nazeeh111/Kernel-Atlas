"""Recompute all archived observations selected by the counterfactual search."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from atlas.archive import PROFILES, store_panel
from atlas.core import save
from atlas.replay import replay, replay_summary

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--target", action="store_true")
    p.add_argument("--out", type=Path, default=Path("scratch/replay"))
    args = p.parse_args()
    if args.target:
        from atlas.freeze import verify

        verify()
    device = PROFILES["target_replay" if args.target else "validation"]
    run = replay(device)
    store_panel(args.out / (device + ".json.gz"), run)
    rows = replay_summary(run)
    save(args.out / (device + "-points.json"), rows)
    for r in rows:
        if r["checkpoint"] == 16:
            print(r["policy"], round(r["speed"], 3), r["selected"], round(r["trials"], 1))
